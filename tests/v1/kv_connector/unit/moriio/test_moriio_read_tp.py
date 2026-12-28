# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mock end-to-end MoRIIO READ: what lands on decode, and who is released.

Every decode rank runs the real read path (source resolution, offsets,
completion polling) on real cache views; a fake MoRI transport copies the
planned bytes out of the prefill ranks' caches. Checks that every decode rank
ends up with exactly its shard, and that every prefill rank holding the
request is released as many times as it waits for.
"""

import dataclasses
import queue
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import msgspec
import pytest
import torch

from vllm.config import KVTransferConfig, ParallelConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import ssm_conv_transfer_utils
from vllm.distributed.kv_transfer.kv_connector.v1.moriio import (
    moriio_common,
    moriio_connector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    HandshakeError,
    MoRIIOAgentMetadata,
    MoRIIOConfig,
    MoRIIOConnectorMetadata,
    MoRIIOConstants,
    MoRIIOError,
    MoRIIOMode,
    MoRIIOTransferAck,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector import (
    get_moriio_read_holder_tp_ranks,
    resolve_moriio_transfer_ack,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
    MoRIIOWrapper,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_layout import (
    HeadLayout,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from .test_moriio_hetero_tp_write import (
    DECODE_BLOCKS,
    MODELS,
    NUM_BLOCKS,
    PREFILL_BLOCKS,
    Rank,
    _build_rank,
    _expected,
    _global_state,
    _groups,
)

pytestmark = pytest.mark.cpu_test

NOTIFY_PORT = 30000
LAYOUTS = [
    (KVCacheLayout.LBNHC, KVCacheLayout.LBNHC),
    (KVCacheLayout.LBHNC, KVCacheLayout.LBHNC),
    (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC),
]
LAYOUT_IDS = ["token-major", "head-major", "mixed"]


class _Status:
    def __init__(self, ok: bool = True):
        self.ok = ok

    def Succeeded(self):
        return self.ok

    def Failed(self):
        return not self.ok

    def Message(self):
        return "" if self.ok else "failed"

    def Code(self):
        return 0 if self.ok else 1


class _Session:
    def __init__(self, local: torch.Tensor, remote: torch.Tensor, tp_rank: int):
        self.local, self.remote, self.tp_rank = local, remote, tp_rank


def _metadata(rank: Rank) -> MoRIIOAgentMetadata:
    worker = rank.worker
    metadata = MoRIIOAgentMetadata(
        engine_id="prefill",
        agent_metadata=b"",
        kv_caches_base_addr=[],
        num_blocks=NUM_BLOCKS,
        block_len=0,
        attn_backend_name="test",
        kv_head_layouts={
            name: layout.to_wire() for name, layout in worker.kv_head_layouts.items()
        },
        mamba_state_layouts={
            name: layout.to_wire()
            for name, layout in worker.mamba_state_layouts.items()
        },
        attention_block_sizes=worker.attention_block_sizes,
    )
    # The handshake carries the metadata as msgpack.
    return msgspec.msgpack.decode(
        msgspec.msgpack.encode(metadata), type=MoRIIOAgentMetadata
    )


def _make_reader(
    consumer: Rank,
    producers: list[Rank] | dict[int, list[Rank]],
    backend: str,
    monkeypatch: pytest.MonkeyPatch,
    fail: bool = False,
    prewarmed: dict[str, int] | None = None,
    dp_rank: int = 0,
    session_keys: list[str] | None = None,
) -> list:
    """Route the decode rank's reads to the prefill ranks; return its releases.

    With `prewarmed` (session key -> dialed prefill rank, filled by
    `_prewarm`), a read may only use a session the eager handshake opened.
    """
    worker = consumer.worker
    released: list = []
    read_from: list[int] = []
    producers_by_dp = {0: producers} if isinstance(producers, list) else producers

    def get_built_session(engine_id: str):
        remote_dp_rank = int(engine_id.rsplit("_dp", 1)[1].split("_tp", 1)[0])
        peers = producers_by_dp[remote_dp_rank]
        if session_keys is not None:
            session_keys.append(engine_id)
        if prewarmed is not None:
            assert engine_id in prewarmed, (engine_id, sorted(prewarmed))
            tp_rank = prewarmed[engine_id]
        elif "_tp" in engine_id:
            tp_rank = int(engine_id.rsplit("_tp", 1)[1])
        else:
            tp_rank = worker._remote_tp_rank(len(peers))
        remote = peers[tp_rank]
        sessions = [
            _Session(local, remote_region, tp_rank)
            for local, remote_region in zip(
                consumer.regions, remote.regions, strict=True
            )
        ]
        return sessions, _metadata(remote)

    def read_remote_data(sizes, local_offsets, remote_offsets, session):
        read_from.append(session.tp_rank)
        for size, local, remote in zip(sizes, local_offsets, remote_offsets):
            session.local[local : local + size] = session.remote[remote : remote + size]
        return _Status(not fail)

    def send_notify(transfer_id, host, port, message_type=None, message_fields=None):
        released.append((int(port) - NOTIFY_PORT, message_type, message_fields))

    worker.mode = MoRIIOMode.READ
    worker.is_producer = False
    worker.dp_rank = dp_rank
    worker._num_mamba_transfer_groups = 1 if worker._has_mamba else 0
    worker._num_attn_transfer_groups = (
        len(set(worker.layer_to_group.values())) - worker._num_mamba_transfer_groups
    )
    # _groups() puts attention groups before mamba, as the READ payload does.
    worker._hybrid_payload_index_by_layer = dict(worker.layer_to_group)
    worker.moriio_config = SimpleNamespace(
        backend=backend,
        transfer_timeout=30.0,
        recv_abort_timeout=600.0,
        qp_per_transfer=1,
    )
    monkeypatch.setattr(worker, "_get_built_session", get_built_session)
    worker.moriio_wrapper = SimpleNamespace(
        lock=threading.Lock(),
        read_remote_data=read_remote_data,
        send_notify=send_notify,
        poll_transfer_batch=lambda statuses: MoRIIOWrapper.poll_transfer_batch(
            None, statuses
        ),
    )
    worker._recving_transfers = defaultdict(dict)
    worker._recving_transfers_start = {}
    worker._recving_transfers_callback_addr = {}
    worker._recving_local_blocks = {}
    worker._reads_issued_this_step = []
    worker._invalid_block_ids = set()
    worker._failed_sync_recving = set()
    worker._unzeroed_read_block_ids = set()
    worker._failed_read_block_ids_to_zero = set()
    consumer.sent = read_from
    return released


def _meta(groups: list[str], producer_tp: int) -> ReqMeta:
    return ReqMeta(
        transfer_id="t",
        local_block_ids=[DECODE_BLOCKS[g] for g in groups],
        remote_block_ids=[PREFILL_BLOCKS[g] for g in groups],
        remote_host="prefill",
        remote_port=0,
        remote_handshake_port=0,
        remote_notify_port=NOTIFY_PORT,
        # start_load_kv keys the remote engine as host:handshake_port.
        remote_engine_id="prefill:0",
        tp_size=producer_tp,
        remote_dp_size=1,
    )


def _prewarm(consumer: Rank, meta: ReqMeta, monkeypatch) -> dict[str, int]:
    """Run the eager handshake; return session key -> dialed prefill rank."""
    worker = consumer.worker
    prewarmed: dict[str, int] = {}

    def handshake(host, port, tp_size, engine_id, dp_rank, tp_rank):
        prewarmed[engine_id] = (
            worker._remote_tp_rank(tp_size) if tp_rank is None else tp_rank
        )
        return set()

    monkeypatch.setattr(worker, "_moriio_handshake", handshake)
    worker._handshake_initiation_executor = ThreadPoolExecutor(1)
    worker._handshake_lock = threading.Lock()
    worker._eager_handshaked_engines = set()
    worker._handshake_cooldowns = {}
    worker._remote_agents = {}
    worker.layer_name_to_remote_kv_cache_metadata = {}
    worker.tp_group = SimpleNamespace(cpu_group=None)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **k: None)
    metadata = MoRIIOConnectorMetadata()
    metadata.reqs_to_recv["req"] = meta
    worker._eager_handshake_all_dp_ranks(metadata)
    worker._handshake_initiation_executor.shutdown()
    assert prewarmed
    return prewarmed


def _ranks(model, producer_tp, consumer_tp, hma, layouts, state):
    producers = [
        _build_rank(model, p, producer_tp, layouts[0], hma, state, True)
        for p in range(producer_tp)
    ]
    consumers = [
        _build_rank(model, d, consumer_tp, layouts[1], hma, state, False)
        for d in range(consumer_tp)
    ]
    return producers, consumers


def _read_all(
    model,
    producer_tp,
    consumer_tp,
    hma,
    layouts,
    monkeypatch,
    backend="xgmi",
    advertised_tp=None,
):
    """Run every decode rank's READ; return the releases per prefill rank.

    `advertised_tp` is the prefill TP size the request carries, which is 0
    when the proxy does not forward it.
    """
    if advertised_tp is None:
        advertised_tp = producer_tp
    heads, layers = MODELS[model]
    state = _global_state(layers, heads)
    groups = _groups(model, hma)
    producers, consumers = _ranks(model, producer_tp, consumer_tp, hma, layouts, state)
    releases: dict[int, list] = defaultdict(list)
    for consumer in consumers:
        released = _make_reader(consumer, producers, backend, monkeypatch)
        consumer.worker._read_blocks_for_req("req", _meta(groups, advertised_tp))
        assert consumer.worker._pop_done_transfers() == {"t"}
        for p, message_type, fields in released:
            releases[p].append((message_type, fields))
        for layer in layers:
            cache = consumer.caches[layer.name]
            received = cache.view(NUM_BLOCKS, -1) if layer.kind == "mamba" else cache
            expected = _expected(
                layer,
                layer.group if hma else "full",
                state,
                heads,
                consumer.tp_rank,
                consumer_tp,
                received,
            )
            assert torch.equal(received, expected), (layer.name, consumer.tp_rank)
    return releases


def _assert_released(releases: dict[int, list], producer_tp: int) -> None:
    """Every prefill rank frees the request exactly once, after its last ACK."""
    for p in range(producer_tp):
        counts: dict = {}
        completed: set = set()
        resolved = [
            resolve_moriio_transfer_ack(
                MoRIIOTransferAck("t", fields["consumer_tp_size"]),
                producer_tp_size=producer_tp,
                live_transfer_ids={"t"},
                notification_counts=counts,
                completed_transfer_ids=completed,
            )
            for message_type, fields in releases[p]
            if message_type == "release"
        ]
        assert resolved and resolved[-1] == "t", (p, releases[p])
        assert resolved.count("t") == 1, (p, releases[p])


@pytest.fixture(autouse=True)
def _conv_dim_first(monkeypatch):
    monkeypatch.setattr(
        ssm_conv_transfer_utils, "is_conv_state_dim_first", lambda: True
    )


@pytest.mark.parametrize("layouts", LAYOUTS, ids=LAYOUT_IDS)
@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize(
    ("model", "hma"),
    [
        (model, hma)
        for model in MODELS
        for hma in (True, False)
        # Recurrent state needs the hybrid KV cache manager.
        if hma or "hybrid" not in model
    ],
)
def test_equal_tp_read_lands_every_byte(model, hma, tp, layouts, monkeypatch):
    """Prefill and decode may lay heads and tokens out differently."""
    _assert_released(_read_all(model, tp, tp, hma, layouts, monkeypatch), tp)


@pytest.mark.parametrize("local_dp_rank", [0, 1])
def test_dp2_tp2_read_uses_remote_dp1_and_releases_its_holders(
    local_dp_rank, monkeypatch
):
    """READ must use the request's DP rank for both sessions and releases."""
    heads, layers = MODELS["gqa"]
    state = _global_state(layers, heads)
    other_state = {name: values.bitwise_xor(255) for name, values in state.items()}
    producers, consumers = _ranks("gqa", 2, 2, True, LAYOUTS[0], state)
    other_producers, _ = _ranks("gqa", 2, 2, True, LAYOUTS[0], other_state)
    releases: dict[int, list] = defaultdict(list)
    kv_config = KVTransferConfig(
        kv_connector="MoRIIOConnector",
        kv_role="kv_producer",
        kv_connector_extra_config={
            "host_ip": "127.0.0.1",
            "http_port": 8000,
            "handshake_port": 29000,
            "notify_port": NOTIFY_PORT,
            "read_mode": True,
            "backend": "xgmi",
        },
    )
    monkeypatch.setattr(
        moriio_common, "get_tensor_model_parallel_world_size", lambda: 2
    )
    dialed = []
    peers = {
        "tcp://prefill:29002": producers[0],
        "tcp://prefill:29003": producers[1],
    }

    @contextmanager
    def handshake_socket(socket_type, path, identity=None):
        dialed.append(path)
        frames = iter(
            [
                (b"", msgspec.msgpack.encode(_metadata(peers[path]))),
                (b"", msgspec.msgpack.encode({})),
            ]
        )

        def send(message):
            assert message == MoRIIOConstants.GET_META_MSG

        yield SimpleNamespace(send=send, recv_multipart=lambda: next(frames))

    monkeypatch.setattr(moriio_connector, "zmq_ctx", handshake_socket)

    for consumer in consumers:
        session_keys: list[str] = []
        released = _make_reader(
            consumer,
            {0: other_producers, 1: producers},
            "xgmi",
            monkeypatch,
            dp_rank=local_dp_rank,
            session_keys=session_keys,
        )
        meta = _meta(["full"], 2)
        meta.remote_dp_size = 2
        meta.remote_dp_rank = 1
        meta.remote_handshake_port = 29000
        meta.remote_engine_id = "prefill:29000"
        session_key = "prefill:29000_dp1"
        worker = consumer.worker
        worker.local_kv_cache_metadata = []
        worker.remote_kv_cache_metadata = []
        worker.remote_moriio_metadata = {}
        worker.layer_name_to_remote_kv_cache_metadata = {}
        agent_name = f"prefill-dp1-tp{consumer.tp_rank}"
        worker.moriio_wrapper.register_remote_engine = lambda _, name=agent_name: name
        dialed.clear()
        assert worker._moriio_handshake(
            meta.remote_host,
            meta.remote_handshake_port,
            meta.tp_size,
            session_key,
            meta.remote_dp_rank,
        ) == {agent_name}
        monkeypatch.setattr(
            moriio_common,
            "get_tensor_model_parallel_rank",
            lambda rank=consumer.tp_rank: rank,
        )
        config = MoRIIOConfig.from_vllm_config(
            VllmConfig(
                kv_transfer_config=kv_config,
                parallel_config=ParallelConfig(
                    data_parallel_size=2,
                    data_parallel_rank=1,
                    data_parallel_size_local=2,
                ),
            )
        )
        expected_offset = (2, 3)[consumer.tp_rank]
        assert config.handshake_port + config.port_offset == 29000 + expected_offset
        assert dialed == [f"tcp://prefill:{config.handshake_port + config.port_offset}"]
        assert config.notify_port == NOTIFY_PORT + expected_offset
        consumer.worker._read_blocks_for_req("req", meta)

        assert session_keys == [session_key]
        assert set(consumer.sent) == {consumer.tp_rank}
        assert released == []
        for layer in layers:
            received = consumer.caches[layer.name]
            expected = _expected(
                layer, "full", state, heads, consumer.tp_rank, 2, received
            )
            assert torch.equal(received, expected), (layer.name, consumer.tp_rank)

        assert consumer.worker._pop_done_transfers() == {"t"}
        # DP1's TP ranks are at offsets 2 and 3, independent of local DP.
        assert released == [(expected_offset, "release", {"consumer_tp_size": 2})]
        for _, message_type, fields in released:
            releases[consumer.tp_rank].append((message_type, fields))
        assert consumer.worker._pop_done_transfers() == set()
        assert len(released) == 1

    _assert_released(releases, 2)


@pytest.mark.parametrize("layouts", LAYOUTS, ids=LAYOUT_IDS)
@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("model", list(MODELS))
def test_read_without_advertised_prefill_tp_is_homogeneous(
    model, tp, layouts, monkeypatch
):
    """A request without the prefill TP size (0) reads as equal TP."""
    _assert_released(
        _read_all(model, tp, tp, True, layouts, monkeypatch, advertised_tp=0), tp
    )


@pytest.mark.parametrize("layouts", LAYOUTS, ids=LAYOUT_IDS)
@pytest.mark.parametrize(
    ("model", "producer_tp", "consumer_tp"),
    [
        *(("mla", p, d) for p, d in [(1, 2), (2, 4), (2, 1), (4, 2), (1, 4), (4, 1)]),
        # Two KV heads are replicated once both sides have at least two ranks.
        ("gqa_replicated", 2, 4),
        ("gqa_replicated", 4, 2),
    ],
)
def test_replicated_read_releases_every_holder(
    model, producer_tp, consumer_tp, layouts, monkeypatch
):
    """In fan-in each decode rank reads one copy and releases every holder."""
    releases = _read_all(model, producer_tp, consumer_tp, True, layouts, monkeypatch)
    _assert_released(releases, producer_tp)


def test_flexible_mirror_spreads_reads_and_releases_every_holder(monkeypatch):
    """MLA decode TP1 under prefill TP4 over RDMA: the round-robin picks a
    different prefill rank per request, and all four are released each time."""
    heads, layers = MODELS["mla"]
    state = _global_state(layers, heads)
    producers, (consumer,) = _ranks("mla", 4, 1, True, LAYOUTS[0], state)
    consumer.worker.moriio_config = SimpleNamespace(backend="rdma")
    prewarmed = _prewarm(consumer, _meta(["full"], 4), monkeypatch)
    assert sorted(prewarmed.values()) == [0, 1, 2, 3]
    released = _make_reader(
        consumer, producers, "rdma", monkeypatch, prewarmed=prewarmed
    )
    picked = []
    for _ in range(4):
        consumer.sent.clear()
        released.clear()
        consumer.worker._read_blocks_for_req("req", _meta(["full"], 4))
        assert consumer.worker._pop_done_transfers() == {"t"}
        picked.append(set(consumer.sent))
        assert sorted(p for p, _, _ in released) == [0, 1, 2, 3]
    assert picked == [{0}, {1}, {2}, {3}]


def test_xgmi_mirror_reads_the_fixed_source(monkeypatch):
    """Over xGMI there is no NIC to balance, and MoRI cannot open sessions to
    every peer GPU, so the replicated MLA copy is read from one fixed rank,
    over the one session the eager handshake opened."""
    heads, layers = MODELS["mla"]
    state = _global_state(layers, heads)
    producers, (consumer,) = _ranks("mla", 4, 1, True, LAYOUTS[0], state)
    consumer.worker.moriio_config = SimpleNamespace(backend="xgmi")
    prewarmed = _prewarm(consumer, _meta(["full"], 4), monkeypatch)
    assert len(prewarmed) == 1
    released = _make_reader(
        consumer, producers, "xgmi", monkeypatch, prewarmed=prewarmed
    )
    for _ in range(3):
        consumer.sent.clear()
        released.clear()
        consumer.worker._read_blocks_for_req("req", _meta(["full"], 4))
        assert consumer.worker._pop_done_transfers() == {"t"}
        assert set(consumer.sent) == set(prewarmed.values())
        assert sorted(p for p, _, _ in released) == [0, 1, 2, 3]


@pytest.mark.parametrize(
    ("producer_tp", "consumer_tp", "advertised_tp"),
    [(4, 2, 4), (2, 4, 2), (2, 2, 0)],
)
def test_aborted_read_releases_every_holder(
    producer_tp, consumer_tp, advertised_tp, monkeypatch
):
    heads, layers = MODELS["mla"]
    state = _global_state(layers, heads)
    producers, consumers = _ranks(
        "mla", producer_tp, consumer_tp, True, LAYOUTS[0], state
    )
    for consumer in consumers:
        released = _make_reader(consumer, producers, "xgmi", monkeypatch)
        consumer.worker._read_blocks(
            local_block_ids=[],
            remote_block_ids=[PREFILL_BLOCKS["full"]],
            dst_engine_id="prefill",
            request_id="req",
            transfer_id="t",
            remote_host="prefill",
            remote_notify_port=NOTIFY_PORT,
            remote_tp_size=advertised_tp,
        )
        holders = get_moriio_read_holder_tp_ranks(
            consumer.tp_rank, consumer_tp, producer_tp
        )
        assert sorted(p for p, _, _ in released) == sorted(holders)
        assert consumer.sent == []


def test_failed_read_releases_every_holder(monkeypatch):
    heads, layers = MODELS["mla"]
    state = _global_state(layers, heads)
    producers, (consumer,) = _ranks("mla", 2, 1, True, LAYOUTS[0], state)
    released = _make_reader(consumer, producers, "xgmi", monkeypatch, fail=True)
    consumer.worker._read_blocks_for_req("req", _meta(["full"], 2))
    # A failed read is a load error, not a completion.
    assert consumer.worker._pop_done_transfers() == set()
    assert sorted(p for p, _, _ in released) == [0, 1]
    assert consumer.worker._invalid_block_ids == set(DECODE_BLOCKS["full"])


def _fail_handshakes_to(worker, bad_host: str, monkeypatch) -> None:
    def handshake(host, port, tp_size, engine_id, dp_rank, tp_rank):
        if host == bad_host:
            raise HandshakeError("unexpected frame")
        return set()

    worker._moriio_handshake = handshake
    worker._handshake_initiation_executor = ThreadPoolExecutor(1)
    worker._handshake_lock = threading.Lock()
    worker._eager_handshaked_engines = set()
    worker._handshake_cooldowns = {}
    worker._remote_agents = {}
    worker.layer_name_to_remote_kv_cache_metadata = {}
    worker.tp_group = SimpleNamespace(cpu_group=None)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **k: None)


def test_failed_handshake_fails_only_its_requests(monkeypatch):
    """A failed prefill handshake turns that engine's requests into released
    load errors; other engines' requests are still read, and the failed
    engine is retried next step instead of failing the whole decode step.
    Its destinations were neither zeroed nor read, so they are queued for
    zeroing."""
    heads, layers = MODELS["mla"]
    state = _global_state(layers, heads)
    producers, (consumer,) = _ranks("mla", 2, 1, True, LAYOUTS[0], state)
    worker = consumer.worker
    _make_reader(consumer, producers, "xgmi", monkeypatch)
    _fail_handshakes_to(worker, "bad", monkeypatch)
    sent = []
    worker.moriio_wrapper.send_notify = lambda transfer_id, host, port, **_: (
        sent.append((transfer_id, host, int(port) - NOTIFY_PORT))
    )
    worker.moriio_wrapper.waiting_for_transfer_complete = lambda *a, **k: None
    worker._ready_requests = queue.Queue()
    worker.load_ready_flag = {}
    metadata = MoRIIOConnectorMetadata()
    metadata.reqs_to_recv["req-bad"] = dataclasses.replace(
        _meta(["full"], 2),
        transfer_id="t-bad",
        remote_host="bad",
        local_block_ids=[[90, 91]],
    )
    metadata.reqs_to_recv["req-ok"] = _meta(["full"], 2)
    metadata.unzeroed_read_block_ids = {90, *DECODE_BLOCKS["full"]}

    worker.start_load_kv(metadata)
    worker._handshake_initiation_executor.shutdown()

    assert worker._invalid_block_ids == {90, 91}
    assert worker._failed_read_block_ids_to_zero == {90}
    assert sorted(s for s in sent if s[0] == "t-bad") == [
        ("t-bad", "bad", 0),
        ("t-bad", "bad", 1),
    ]
    # start_load_kv released the readable request once its read completed.
    assert sorted(s for s in sent if s[0] == "t") == [
        ("t", "prefill", 0),
        ("t", "prefill", 1),
    ]
    assert worker._eager_handshaked_engines == {"prefill:0"}


def test_tp_vote_fails_an_engine_another_rank_could_not_reach(monkeypatch):
    """This rank's handshake succeeds but a peer rank's fails: the vote makes
    this rank skip the reads too. The engine is not handshaked again for its
    next few references, since a timed-out handshake stalls the whole batch,
    and then it is retried."""
    heads, layers = MODELS["mla"]
    state = _global_state(layers, heads)
    producers, (consumer,) = _ranks("mla", 1, 1, True, LAYOUTS[0], state)
    worker = consumer.worker
    _make_reader(consumer, producers, "xgmi", monkeypatch)
    _fail_handshakes_to(worker, "bad", monkeypatch)
    handshakes = []
    succeed = worker._moriio_handshake

    def record_handshake(*a):
        handshakes.append(a)
        return succeed(*a)

    worker._moriio_handshake = record_handshake
    released = []
    worker.moriio_wrapper.send_notify = lambda transfer_id, *a, **k: released.append(
        transfer_id
    )
    worker.moriio_wrapper.waiting_for_transfer_complete = lambda *a, **k: None
    worker._ready_requests = queue.Queue()
    worker.load_ready_flag = {}

    def step(req_id, vote):
        monkeypatch.setattr(
            torch.distributed, "all_reduce", lambda t, *a, **k: t.fill_(vote)
        )
        metadata = MoRIIOConnectorMetadata()
        meta = _meta(["full"], 1)
        metadata.reqs_to_recv[req_id] = meta
        worker._invalid_block_ids.clear()
        worker.start_load_kv(metadata)
        return meta

    meta = step("req-0", vote=0)
    assert worker._invalid_block_ids == set(meta.local_block_ids[0])
    assert worker._pop_done_transfers() == set()
    assert worker._eager_handshaked_engines == set()

    for i in range(MoRIIOConstants.HANDSHAKE_FAILURE_COOLDOWN):
        meta = step(f"req-cooldown-{i}", vote=2)
        assert worker._invalid_block_ids == set(meta.local_block_ids[0])
    assert len(handshakes) == 1

    released.clear()
    step("req-retry", vote=2)
    worker._handshake_initiation_executor.shutdown()
    assert len(handshakes) == 2
    assert worker._invalid_block_ids == set()
    # start_load_kv released the request once its read completed.
    assert released == ["t"]
    assert worker._pop_done_transfers() == set()
    assert worker._eager_handshaked_engines == {"prefill:0"}
    assert worker._handshake_cooldowns == {}


def test_release_to_a_failing_engine_skips_the_handshake(monkeypatch):
    """A release carries no blocks and only notifies prefill, so it neither
    handshakes nor counts toward a failed engine's cooldown."""
    heads, layers = MODELS["mla"]
    state = _global_state(layers, heads)
    producers, (consumer,) = _ranks("mla", 1, 1, True, LAYOUTS[0], state)
    worker = consumer.worker
    _make_reader(consumer, producers, "xgmi", monkeypatch)
    _fail_handshakes_to(worker, "bad", monkeypatch)
    handshakes = []
    fail = worker._moriio_handshake

    def record_handshake(*a):
        handshakes.append(a)
        return fail(*a)

    worker._moriio_handshake = record_handshake
    sent = []
    worker.moriio_wrapper.send_notify = lambda transfer_id, host, port, **_: (
        sent.append(transfer_id)
    )
    worker.moriio_wrapper.waiting_for_transfer_complete = lambda *a, **k: None
    worker._ready_requests = queue.Queue()
    worker.load_ready_flag = {}
    metadata = MoRIIOConnectorMetadata()
    metadata.reqs_to_recv["req-release"] = dataclasses.replace(
        _meta(["full"], 1),
        transfer_id="t-release",
        remote_host="bad",
        local_block_ids=[[]],
    )

    worker.start_load_kv(metadata)
    worker._handshake_initiation_executor.shutdown()

    assert handshakes == []
    assert sent == ["t-release"]
    assert worker._invalid_block_ids == set()
    assert worker._handshake_cooldowns == {}


@pytest.mark.parametrize("model", ["mla_hybrid", "sliding"])
def test_failed_handshake_without_block_recovery_fails_the_request(model, monkeypatch):
    """With several KV cache groups or recurrent state, a failed handshake is
    reported per request for the scheduler to recover, not raised."""
    heads, layers = MODELS[model]
    state = _global_state(layers, heads)
    producers, (consumer,) = _ranks(model, 1, 1, True, LAYOUTS[0], state)
    worker = consumer.worker
    _make_reader(consumer, producers, "xgmi", monkeypatch)
    _fail_handshakes_to(worker, "prefill", monkeypatch)
    metadata = MoRIIOConnectorMetadata()
    meta = _meta(["full"], 1)
    metadata.reqs_to_recv["req"] = meta

    assert worker._eager_handshake_all_dp_ranks(metadata) == {"prefill:0"}
    worker._handshake_initiation_executor.shutdown()
    meta.remote_engine_id = "prefill:0"
    worker._fail_recv_without_read("req", meta)

    assert worker._failed_sync_recving == {"req"}
    assert worker._invalid_block_ids == set()


def _mixed_layout_pair():
    """Equal-TP GQA ranks whose layouts differ, so reads go head by head."""
    heads, layers = MODELS["gqa"]
    state = _global_state(layers, heads)
    (producer,), (consumer,) = _ranks("gqa", 1, 1, True, LAYOUTS[2], state)
    return producer, consumer


def test_head_read_rejects_peer_with_other_head_count():
    producer, consumer = _mixed_layout_pair()
    metadata = _metadata(producer)
    layout = HeadLayout.from_wire(metadata.kv_head_layouts["attn0"])
    metadata.kv_head_layouts["attn0"] = layout._replace(
        num_heads=layout.num_heads // 2
    ).to_wire()
    with pytest.raises(MoRIIOError, match="KV heads per rank"):
        consumer.worker._compute_read_attention_offsets(
            "attn0",
            DECODE_BLOCKS["full"],
            PREFILL_BLOCKS["full"],
            metadata,
            remote_tp_size=1,
            remote_engine_id="prefill",
        )


@pytest.mark.parametrize(
    ("local", "remote", "match"),
    [
        ([NUM_BLOCKS], [0], f"local block id {NUM_BLOCKS} is outside"),
        ([0], [NUM_BLOCKS], f"remote block id {NUM_BLOCKS} is outside"),
        ([0], [-1], "remote block id -1 is outside"),
    ],
)
def test_head_read_rejects_block_ids_outside_the_cache(local, remote, match):
    producer, consumer = _mixed_layout_pair()
    with pytest.raises(ValueError, match=match):
        consumer.worker._compute_read_attention_offsets(
            "attn0",
            local,
            remote,
            _metadata(producer),
            remote_tp_size=1,
            remote_engine_id="prefill",
        )


def test_head_read_rejects_more_local_than_remote_blocks():
    producer, consumer = _mixed_layout_pair()
    remote = PREFILL_BLOCKS["full"]
    with pytest.raises(ValueError, match="longer than remote_block_ids"):
        consumer.worker._compute_read_attention_offsets(
            "attn0",
            DECODE_BLOCKS["full"][: len(remote)] + [0],
            remote,
            _metadata(producer),
            remote_tp_size=1,
            remote_engine_id="prefill",
        )


@pytest.mark.parametrize(
    ("local_tp_rank", "local_tp_size", "remote_tp_size", "expected"),
    [
        (1, 2, 2, (1,)),
        (3, 4, 2, (1,)),
        (1, 2, 4, (2, 3)),
        (0, 1, 8, tuple(range(8))),
    ],
)
def test_read_holder_tp_ranks(local_tp_rank, local_tp_size, remote_tp_size, expected):
    assert (
        get_moriio_read_holder_tp_ranks(local_tp_rank, local_tp_size, remote_tp_size)
        == expected
    )
