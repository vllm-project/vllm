# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import queue
import threading
import time
from collections import defaultdict
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlAutoConnector
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.auto_scheduler import (
    NixlAutoConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.auto_worker import (
    NixlAutoConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
    RemoteMeta,
    ReqMeta,
    choose_transfer_direction,
    compute_nixl_compatibility_hash,
)

from .utils import create_vllm_config, make_nixl_push_scheduler

pytestmark = pytest.mark.cpu_test

_PREFILL = "prefill-engine"


@pytest.mark.parametrize(
    ("consumer", "consumer_sees", "producer", "producer_sees", "expected"),
    [
        (["d"], ["d", "p"], ["p"], ["p"], ("pull", True, False)),
        (["d"], ["d"], ["p"], ["p", "d"], ("push", False, True)),
        (["d"], ["d", "p"], ["p"], ["p", "d"], ("pull", True, True)),
        (["d"], ["d"], ["p"], ["p"], ("pull", False, False)),
        ([], [], ["p"], ["p"], ("pull", False, False)),
        (["d"], ["d"], [], [], ("pull", False, False)),
        (["d0", "d1"], ["d0", "d1"], ["p"], ["p", "d0"], ("pull", False, False)),
    ],
)
def test_choose_transfer_direction(
    consumer, consumer_sees, producer, producer_sees, expected
):
    assert (
        choose_transfer_direction(consumer, consumer_sees, producer, producer_sees)
        == expected
    )


def test_auto_connector_is_registered():
    assert KVConnectorFactory._registry["NixlAutoConnector"]() is NixlAutoConnector


@pytest.mark.skip_global_cleanup
def test_auto_mode_has_its_own_compatibility_hash():
    config = create_vllm_config()
    hashes = {
        compute_nixl_compatibility_hash(config, "FLASH_ATTN", transfer_mode=mode)
        for mode in ("pull", "push", "auto")
    }
    assert len(hashes) == 3


class _Blocks:
    def __init__(self, block_ids: tuple[list[int], ...]):
        self._block_ids = block_ids

    def get_unhashed_block_ids_all_groups(self) -> tuple[list[int], ...]:
        return self._block_ids

    def get_num_hashed_blocks_per_group(self) -> tuple[int, ...]:
        return tuple(0 for _ in self._block_ids)


def _scheduler() -> NixlAutoConnectorScheduler:
    sched = make_nixl_push_scheduler()
    sched.__class__ = NixlAutoConnectorScheduler
    sched._registration_generation = 0
    sched.kv_recompute_threshold = 0
    sched.get_exchange_clipped_blocks = lambda block_ids, clip_ssm=True: block_ids
    return sched


def _decode_request(transfer_id: str | None = "xfer-0") -> MagicMock:
    request = MagicMock()
    request.request_id = "decode-req"
    params: dict[str, Any] = {
        "do_remote_prefill": True,
        "do_remote_decode": False,
        "remote_block_ids": ([1, 2, 3],),
        "remote_engine_id": _PREFILL,
        "remote_request_id": "prefill-req",
        "remote_host": "10.0.0.1",
        "remote_port": 5601,
        "tp_size": 1,
    }
    if transfer_id is not None:
        params["transfer_id"] = transfer_id
    request.kv_transfer_params = params
    return request


def _prefill_request(transfer_id: str | None = "xfer-0") -> MagicMock:
    from vllm.v1.request import RequestStatus

    request = MagicMock()
    request.request_id = "prefill-req"
    request.num_computed_tokens = 48
    request.status = RequestStatus.FINISHED_LENGTH_CAPPED
    params: dict[str, Any] = {"do_remote_prefill": False, "do_remote_decode": True}
    if transfer_id is not None:
        params["transfer_id"] = transfer_id
    request.kv_transfer_params = params
    return request


def test_decode_stages_a_pull_recv_and_a_push_registration():
    sched = _scheduler()
    request = _decode_request()

    sched.update_state_after_alloc(request, _Blocks(([10, 11, 12],)), 48)

    staged = sched._reqs_need_recv["decode-req"]
    assert staged[1] == ([10, 11, 12],)
    registration = sched._push_pending_registrations["decode-req"]
    assert registration["transfer_id"] == "xfer-0"
    assert registration["local_block_ids"] == ([10, 11, 12],)
    assert registration["remote_engine_id"] == _PREFILL
    assert registration["decode_engine_id"] == sched.engine_id
    assert sched._push_registration_deadlines["decode-req"] > time.perf_counter()

    sched.update_state_after_alloc(request, _Blocks(([10, 11, 12],)), 48)
    assert len(sched._push_pending_registrations) == 1


def test_decode_without_transfer_id_stages_only_a_pull_recv():
    sched = _scheduler()

    sched.update_state_after_alloc(
        _decode_request(transfer_id=None), _Blocks(([10, 11, 12],)), 48
    )

    assert "decode-req" in sched._reqs_need_recv
    assert sched._push_pending_registrations == {}
    assert sched._push_registration_deadlines == {}


def test_decode_full_prefix_hit_stages_no_push_registration():
    sched = _scheduler()

    sched.update_state_after_alloc(_decode_request(), _Blocks(([],)), 0)

    assert "decode-req" in sched._reqs_need_recv
    assert sched._push_pending_registrations == {}


def test_prefill_exports_pull_params_and_stages_push_blocks():
    sched = _scheduler()

    delay_free, params = sched.request_finished(_prefill_request(), ([4, 5, 6],))

    assert delay_free
    assert params is not None
    assert params["do_remote_prefill"] is True
    assert params["remote_block_ids"] == ([4, 5, 6],)
    assert params["transfer_mode"] == "auto"
    assert "prefill-req" in sched._reqs_need_send
    assert sched._finished_request_blocks["prefill-req"] == ([4, 5, 6],)
    assert sched._newly_finished_push_blocks["prefill-req"] == (([4, 5, 6],), "xfer-0")


def test_prefill_without_transfer_id_exports_only_pull_params():
    sched = _scheduler()

    delay_free, params = sched.request_finished(
        _prefill_request(transfer_id=None), ([4, 5, 6],)
    )

    assert delay_free
    assert params is not None and params["remote_block_ids"] == ([4, 5, 6],)
    assert sched._newly_finished_push_blocks == {}
    assert sched._finished_request_blocks == {}


def _worker(
    own: list[str], visible: list[str], peer: tuple[list[str], list[str]] | None
) -> NixlAutoConnectorWorker:
    worker = object.__new__(NixlAutoConnectorWorker)
    worker._gpu_uuids = own
    worker._visible_gpu_uuids = visible
    worker._peer_gpu_uuids = {} if peer is None else {_PREFILL: peer}
    worker._logged_directions = {}
    worker._auto_registrations = {}
    worker._auto_push_recvs = set()
    worker._remote_agents = {_PREFILL: {(0, 0): "agent"}}
    worker._remote_registration_generations = {}
    worker._invalid_remote_engines = set()
    worker._engine_last_active = {}
    worker._reg_send_inbox = queue.Queue()
    worker._push_writer_wake = threading.Event()
    return worker


def _recv_meta(
    block_ids: tuple[list[int], ...] = ([10, 11],), generation: int = 0
) -> ReqMeta:
    return ReqMeta(
        local_block_ids=block_ids,
        local_physical_block_ids=block_ids,
        tp_size=1,
        remote=RemoteMeta(
            block_ids=([1, 2],),
            host="10.0.0.1",
            port=5601,
            engine_id=_PREFILL,
            request_id="prefill-req",
            registration_generation=generation,
        ),
    )


_PULL_READ = (
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker."
    "NixlPullConnectorWorker._read_blocks_for_req"
)


def test_decode_pushes_when_only_prefill_sees_its_gpu():
    worker = _worker(["d"], ["d"], (["p"], ["p", "d"]))
    registration = {"request_id": "decode-req", "transfer_id": "xfer-0"}
    worker._auto_registrations["decode-req"] = registration

    with patch(_PULL_READ) as pull_read:
        worker._read_blocks_for_req("decode-req", _recv_meta())

    pull_read.assert_not_called()
    assert worker._reg_send_inbox.get_nowait() == ("decode-req", registration)
    assert worker._push_writer_wake.is_set()
    assert worker._auto_push_recvs == {"decode-req"}
    assert worker._auto_registrations == {}
    assert _PREFILL in worker._engine_last_active


@pytest.mark.parametrize(
    "peer",
    [
        (["p"], ["p"]),
        (["p"], ["p", "d"]),
        None,
    ],
)
def test_decode_pulls_when_it_sees_prefill_gpu_or_nobody_does(peer):
    visible = ["d"] if peer is None or peer == (["p"], ["p"]) else ["d", "p"]
    worker = _worker(["d"], visible, peer)
    worker._auto_registrations["decode-req"] = {"request_id": "decode-req"}
    meta = _recv_meta()

    with patch(_PULL_READ) as pull_read:
        worker._read_blocks_for_req("decode-req", meta)

    pull_read.assert_called_once_with("decode-req", meta)
    assert worker._reg_send_inbox.empty()
    assert worker._auto_push_recvs == set()
    assert worker._auto_registrations == {}


def test_decode_pulls_without_a_registration():
    worker = _worker(["d"], ["d"], (["p"], ["p", "d"]))
    meta = _recv_meta()

    with patch(_PULL_READ) as pull_read:
        worker._read_blocks_for_req("decode-req", meta)

    pull_read.assert_called_once_with("decode-req", meta)
    assert worker._reg_send_inbox.empty()


def test_decode_notifies_through_pull_on_a_full_prefix_hit():
    worker = _worker(["d"], ["d"], (["p"], ["p", "d"]))
    worker._auto_registrations["decode-req"] = {"request_id": "decode-req"}
    meta = _recv_meta(block_ids=([],))

    with patch(_PULL_READ) as pull_read:
        worker._read_blocks_for_req("decode-req", meta)

    pull_read.assert_called_once_with("decode-req", meta)
    assert worker._auto_push_recvs == set()


@pytest.mark.parametrize("stale_generation", [False, True])
def test_decode_keeps_the_registration_until_the_handshake_is_current(
    stale_generation,
):
    worker = _worker(["d"], ["d"], (["p"], ["p", "d"]))
    if not stale_generation:
        worker._remote_agents = {}
    registration = {"request_id": "decode-req", "transfer_id": "xfer-0"}
    worker._auto_registrations["decode-req"] = registration
    meta = _recv_meta(generation=1 if stale_generation else 0)

    with patch(_PULL_READ) as pull_read:
        worker._read_blocks_for_req("decode-req", meta)

    pull_read.assert_called_once_with("decode-req", meta)
    assert worker._auto_registrations == {"decode-req": registration}
    assert worker._reg_send_inbox.empty()


def test_decode_pulls_from_an_invalid_engine():
    worker = _worker(["d"], ["d"], (["p"], ["p", "d"]))
    worker._invalid_remote_engines = {_PREFILL}
    worker._auto_registrations["decode-req"] = {"request_id": "decode-req"}
    meta = _recv_meta()

    with patch(_PULL_READ) as pull_read:
        worker._read_blocks_for_req("decode-req", meta)

    pull_read.assert_called_once_with("decode-req", meta)
    assert worker._auto_registrations == {}


def _notif_worker() -> NixlAutoConnectorWorker:
    worker = _worker(["d"], ["d"], None)
    worker._pending_completion_notifs = queue.Queue()
    worker._recving_metadata = {}
    worker._recving_transfers = {}
    worker._received_kv_checksums = {}
    worker._push_senders = defaultdict(dict)
    worker.consumer_notification_counts_by_req = defaultdict(int)
    worker.expected_consumer_notifications_by_req = {}
    worker._reqs_to_send = {}
    worker._reqs_to_process = set()
    worker.xfer_stats = MagicMock()
    return worker


def test_notifs_complete_a_pushed_recv_after_every_sender():
    worker = _notif_worker()
    worker._auto_push_recvs = {"decode-req"}
    worker._recving_metadata["decode-req"] = _recv_meta()
    worker._push_senders[_PREFILL] = {0: 2}

    worker._pending_completion_notifs.put(b"decode-req:2")
    assert worker._get_new_notifs() == set()
    assert "decode-req" not in worker._recving_transfers

    worker._pending_completion_notifs.put(b"decode-req:2")
    assert worker._get_new_notifs() == set()
    assert worker._recving_transfers == {"decode-req": []}


def test_notifs_release_prefill_blocks_after_every_reader():
    worker = _notif_worker()
    worker._reqs_to_send = {"prefill-req": time.perf_counter() + 30}
    worker._reqs_to_process = {"prefill-req"}

    worker._pending_completion_notifs.put(b"prefill-req:2")
    assert worker._get_new_notifs() == set()

    worker._pending_completion_notifs.put(b"prefill-req:2")
    assert worker._get_new_notifs() == {"prefill-req"}
    assert worker._reqs_to_send == {}
    assert worker._reqs_to_process == set()


def test_notifs_extend_leases_on_heartbeats():
    worker = _notif_worker()
    worker._handle_heartbeat = MagicMock()

    worker._pending_completion_notifs.put(b"HB:prefill-req")

    assert worker._get_new_notifs() == set()
    worker._handle_heartbeat.assert_called_once_with("prefill-req")


def test_pushed_recvs_skip_the_remote_lease_check():
    worker = _notif_worker()
    worker._auto_push_recvs = {"pushed"}
    worker._recving_metadata = {"pushed": _recv_meta(), "pulled": _recv_meta()}
    worker._is_remote_read_expired = MagicMock(return_value=True)

    assert worker._get_lease_lapsed_recvs({"pushed", "pulled"}) == {"pulled"}


def _agent_metadata() -> NixlAgentMetadata:
    return NixlAgentMetadata(
        engine_id=_PREFILL,
        agent_metadata=b"agent",
        kv_caches_base_addr=[0],
        device_id=0,
        num_blocks=1,
        block_lens=[1],
        block_strides=[1],
        kv_cache_layout="HND",
        block_size=16,
        attn_backend_name="FLASH_ATTN",
        physical_blocks_per_group=[1],
        gpu_uuids=["p"],
        visible_gpu_uuids=["p", "d"],
    )


@pytest.mark.parametrize(
    ("receiving", "records_senders"), [(None, True), (False, False)]
)
def test_add_remote_agent_records_peer_gpus_and_push_senders(
    receiving, records_senders
):
    worker = _worker(["d"], ["d"], None)
    worker._record_push_senders = MagicMock()
    metadata = _agent_metadata()

    with patch.object(
        NixlBaseConnectorWorker, "add_remote_agent", return_value="agent"
    ) as base_add:
        name = worker.add_remote_agent(metadata, 0, 1, receiving=receiving)

    assert name == "agent"
    assert base_add.call_args.kwargs["receiving"] is receiving
    assert worker._peer_gpu_uuids[_PREFILL] == (["p"], ["p", "d"])
    assert worker._record_push_senders.called is records_senders
