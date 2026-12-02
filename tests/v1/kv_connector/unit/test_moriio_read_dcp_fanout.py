# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoRIIO READ from a TP8 + DCP8 prefill into a TP8 + DCP1 decode.

The prefill keeps its DCP-sharded group (DSA MLA + indexer) with the
interleave equal to the block size, so each decode block is one whole block of
one prefill DCP rank: decode block k <- prefill rank k % 8, block P[k // 8].
The replicated draft window and the KDA recurrent states stay TP rank to TP
rank. Every prefill rank frees its blocks only after all eight decode ranks
released it. Any other DCP pair is refused per request.
"""

import threading
from collections import defaultdict
from types import SimpleNamespace

import msgspec
import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1 import ssm_conv_transfer_utils
from vllm.distributed.kv_transfer.kv_connector.v1.moriio import moriio_connector
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    ROLE,
    MoRIIOAgentMetadata,
    MoRIIOError,
    MoRIIOMode,
    MoRIIOTransferAck,
    ReqMeta,
    get_role,
    set_role,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector import (
    MoRIIOConnectorWorker,
    expand_moriio_dcp_read_blocks,
    get_moriio_expected_ack_count,
    resolve_moriio_read_dcp,
    resolve_moriio_transfer_ack,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
    MoRIIOWrapper,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_layout import (
    kda_conv_ssm,
)
from vllm.distributed.kv_transfer.kv_connector.v1.ssm_conv_transfer_utils import (
    derive_mamba_conv_split,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
    compute_layout_strides,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.request import RequestStatus

from .test_moriio_read_local_hit import BLOCK, WINDOW, _Blocks, _kv_cache_config

pytestmark = pytest.mark.cpu_test

TP = DCP = 8
NOTIFY_PORT = 30000
NUM_BLOCKS = 64
# Physical block ids per transfer group (3 KDA, DSA, draft), shuffled so a
# wrong pairing cannot land by accident.
_PERM = torch.randperm(NUM_BLOCKS, generator=torch.Generator().manual_seed(7))
PRODUCER_TABLE = [[1], [2], [3], _PERM[:8].tolist(), _PERM[8:32].tolist()]
DECODE_TABLE = [[5], [6], [7], _PERM[32:56].tolist(), _PERM[40:64].tolist()]
# GDN-shaped KDA state that splits over 8 TP ranks.
KEY_DIM, V_HEADS, V_DIM, K_DIM, CONV_ROWS = 16, 8, 2, 2, 2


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


# ---------------------------------------------------------------------------
# Layout: the rule matches the block table's slot mapping.
# ---------------------------------------------------------------------------


def _slot_mapping_owner(pos: int, block: int, world: int, interleave: int):
    """ComputeSlotMappingKernel (vllm/v1/worker/block_table.py) for one token:
    (virtual block, owning DCP rank, slot in the owner's physical block)."""
    virtual = block * world
    v, o = divmod(pos, virtual)
    owner = (o // interleave) % world
    local = (o // (world * interleave)) * interleave + o % interleave
    return v, owner, local


@pytest.mark.parametrize("block", [4, 1280])
def test_block_interleave_puts_whole_decode_blocks_on_one_rank(block):
    tokens = list(range(0, 3 * block * DCP + 5)) if block < 64 else None
    if tokens is None:
        tokens = [t for t in range(0, 3 * block * DCP + 5, 97)] + [
            block - 1,
            block,
            block * DCP - 1,
            block * DCP,
        ]
    num_decode_blocks = -(-max(tokens) // block) + 1
    remote = list(range(100, 100 + -(-num_decode_blocks // DCP)))
    local = list(range(num_decode_blocks))
    remote_blocks, sources = expand_moriio_dcp_read_blocks(local, remote, DCP)
    for t in tokens:
        v, owner, slot = _slot_mapping_owner(t, block, DCP, block)
        k = t // block
        assert (remote_blocks[k], sources[k]) == (remote[v], owner), t
        assert slot == t % block, t


def test_token_interleave_is_not_block_aligned():
    """At interleave 1 a decode block is spread over all ranks: no block copy."""
    owners = {_slot_mapping_owner(t, 4, DCP, 1)[1] for t in range(4)}
    assert len(owners) == 4


def test_expand_rejects_a_span_mismatch():
    with pytest.raises(MoRIIOError, match="span mismatch"):
        expand_moriio_dcp_read_blocks(list(range(9)), [1], DCP)
    assert expand_moriio_dcp_read_blocks([], [], DCP) == ([], [])


# ---------------------------------------------------------------------------
# Pairing: accept equal DCP or P-DCP8 (interleave == block) -> D-DCP1.
# ---------------------------------------------------------------------------

_ACCEPT = dict(
    local_tp_size=8,
    local_dcp_size=1,
    local_interleave=1,
    remote_tp_size=8,
    remote_dcp_size=8,
    remote_interleave=BLOCK,
    dcp_block_sizes=[BLOCK, BLOCK],
    supports_fanout=True,
)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, 8),
        # A producer that does not advertise its layout reads as before.
        ({"remote_dcp_size": None, "remote_interleave": None}, 1),
        ({"remote_dcp_size": 1, "remote_interleave": 1}, 1),
        (
            {
                "local_dcp_size": 8,
                "local_interleave": 1,
                "remote_dcp_size": 8,
                "remote_interleave": 1,
            },
            1,
        ),
    ],
)
def test_dcp_pair_accepted(changes, expected):
    assert resolve_moriio_read_dcp(**{**_ACCEPT, **changes}) == expected


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"remote_interleave": 1}, "interleave to equal the block size"),
        ({"remote_interleave": 2 * BLOCK}, "interleave to equal the block size"),
        ({"remote_interleave": None}, "interleave to equal the block size"),
        ({"local_dcp_size": 2}, "unsupported DCP pair"),
        ({"remote_dcp_size": 1, "local_dcp_size": 8}, "unsupported DCP pair"),
        ({"remote_dcp_size": 4}, "spanning its TP group"),
        ({"remote_tp_size": 4, "remote_dcp_size": 4}, "equal TP sizes"),
        ({"supports_fanout": False}, "only implemented for hybrid"),
        ({"dcp_block_sizes": []}, "interleave to equal the block size"),
        (
            {
                "local_dcp_size": 8,
                "local_interleave": 1,
                "remote_dcp_size": 8,
                "remote_interleave": 64,
            },
            "interleave differs",
        ),
    ],
)
def test_dcp_pair_refused(changes, match):
    with pytest.raises(MoRIIOError, match=match):
        resolve_moriio_read_dcp(**{**_ACCEPT, **changes})


# ---------------------------------------------------------------------------
# Scheduler: the producer's params, the decode's pairing (with Q0's trim).
# ---------------------------------------------------------------------------


def _vllm_config(*, producer: bool, dcp: int, interleave: int = 1, tp: int = TP):
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={
                "read_mode": True,
                "host_ip": "127.0.0.1",
                "handshake_port": 6001,
                "notify_port": 6002,
            },
            kv_role="kv_producer" if producer else "kv_consumer",
        ),
        speculative_config=None,
        cache_config=SimpleNamespace(block_size=BLOCK, mamba_cache_mode="align"),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        num_lookahead_tokens=0,
        num_speculative_tokens=0,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            decode_context_parallel_size=dcp,
            cp_kv_cache_interleave_size=interleave,
            data_parallel_rank=0,
            data_parallel_size_local=1,
            data_parallel_size=1,
        ),
    )


def _producer_params(prompt: int, dcp=DCP, interleave=BLOCK, tp=TP) -> dict:
    """What the prefill's request_finished hands the decode."""
    scheduler = moriio_connector.MoRIIOConnectorScheduler(
        _vllm_config(producer=True, dcp=dcp, interleave=interleave, tp=tp),
        "prefill",
        _kv_cache_config(),
    )
    request = SimpleNamespace(
        request_id="req",
        # on_new_request already dropped the last prompt token.
        num_prompt_tokens=prompt - 1,
        kv_transfer_params={"do_remote_decode": True, "transfer_id": "tx"},
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
    )
    delay_free, params = scheduler.request_finished(request, PRODUCER_TABLE)
    assert delay_free and params is not None
    return params


def _decode_scheduler(dcp: int = 1, interleave: int = 1, sharded_draft=False):
    config = _kv_cache_config()
    if sharded_draft:
        # Nothing clears the default flag on a DCP1 decode.
        draft = config.transfer_groups[4]
        draft.kv_cache_spec = SlidingWindowSpec(
            block_size=BLOCK,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.bfloat16,
            sliding_window=WINDOW,
        )
        assert draft.kv_cache_spec.dcp_sharded
    return moriio_connector.MoRIIOConnectorScheduler(
        _vllm_config(producer=False, dcp=dcp, interleave=interleave),
        "decode",
        config,
    )


def _decode_request(prompt: int, params: dict):
    return SimpleNamespace(
        request_id="req", num_prompt_tokens=prompt, kv_transfer_params=dict(params)
    )


def _plan(prompt: int, local_hit: int, sharded_draft=False, **producer) -> ReqMeta:
    scheduler = _decode_scheduler(sharded_draft=sharded_draft)
    request = _decode_request(prompt, _producer_params(prompt, **producer))
    matched, is_async = scheduler.get_num_new_matched_tokens(request, local_hit)
    assert (matched, is_async) == (max(prompt - 1 - local_hit, 0), False)
    scheduler.update_state_after_alloc(request, _Blocks(DECODE_TABLE), matched)
    assert scheduler.take_failed_requests() == set()
    meta = scheduler.build_connector_meta(SchedulerOutput.make_empty())
    return meta.reqs_to_recv["req"]


def _expected_plan(prompt: int, local_hit: int):
    computed = prompt - 1
    end = -(-computed // BLOCK)
    skip = min(local_hit, computed) // BLOCK
    swa_start = max(0, computed - (WINDOW - 1)) // BLOCK
    dsa = list(range(skip, end)) if local_hit < computed else []
    local = [
        [DECODE_TABLE[3][k] for k in dsa],
        DECODE_TABLE[4][swa_start:end] if local_hit < computed else [],
        [5],
        [6],
        [7],
    ]
    remote = [
        [PRODUCER_TABLE[3][k // DCP] for k in dsa],
        PRODUCER_TABLE[4][swa_start:end],
        [1],
        [2],
        [3],
    ]
    sources = [[k % DCP for k in dsa], [], [], [], []]
    return local, remote, sources


# (prompt, local hit): short prompts within one block / one prefill block, a
# prompt not a multiple of the block, hits none / partial / aligned / near-full.
PLANS = [
    (2, 0),
    (BLOCK, 0),
    (BLOCK + 1, 0),
    (BLOCK * DCP, 0),
    (BLOCK * DCP + 2, 0),
    (70, 0),
    (70, 4),
    (70, 13),
    (70, 32),
    (70, 64),
    (70, 68),
]


@pytest.mark.parametrize(("prompt", "local_hit"), PLANS)
def test_decode_pairs_dsa_blocks_with_prefill_dcp_ranks(prompt, local_hit):
    read = _plan(prompt, local_hit)
    local, remote, sources = _expected_plan(prompt, local_hit)
    assert read.local_block_ids == local
    assert read.remote_block_ids == remote
    assert read.read_sources == sources
    assert read.remote_dcp_size == DCP


def test_producer_advertises_its_dcp_layout():
    params = _producer_params(70)
    assert params["remote_dcp_size"] == DCP
    assert params["remote_cp_kv_cache_interleave_size"] == BLOCK
    # Attention payload groups: the DSA group is sharded, the draft is not.
    assert params["remote_dcp_sharded"] == [True, False]
    # The producer's DSA list is in 8-block virtual blocks.
    assert params["remote_block_ids"][0] == PRODUCER_TABLE[3][: -(-69 // 32)]


@pytest.mark.parametrize(("prompt", "local_hit"), [(70, 0), (70, 13)])
def test_draft_follows_the_producer_layout_not_the_decode_flag(prompt, local_hit):
    read = _plan(prompt, local_hit, sharded_draft=True)
    local, remote, sources = _expected_plan(prompt, local_hit)
    assert (read.local_block_ids, read.remote_block_ids) == (local, remote)
    assert read.read_sources == sources


def test_producer_without_sharded_groups_is_refused():
    scheduler = _decode_scheduler()
    params = _producer_params(70)
    del params["remote_dcp_sharded"]
    request = _decode_request(70, params)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
    assert scheduler.take_failed_requests() == {"req"}


def test_complete_local_hit_reads_states_and_releases_all_ranks():
    read = _plan(70, 69)
    assert read.local_block_ids == [[], [], [5], [6], [7]]
    assert read.remote_dcp_size == DCP


@pytest.mark.parametrize(
    "producer",
    [
        {"interleave": 1},
        {"interleave": 2 * BLOCK},
        {"dcp": 4},
        {"dcp": 4, "tp": 4},
    ],
)
def test_mismatched_pair_fails_the_request(producer, monkeypatch):
    errors: list[str] = []
    monkeypatch.setattr(
        moriio_connector.logger, "error", lambda fmt, *a: errors.append(fmt % a)
    )
    scheduler = _decode_scheduler()
    request = _decode_request(70, _producer_params(70, **producer))
    for _ in range(2):
        # Skipped (not scheduled, nothing read) until the scheduler fails it.
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
    assert len(errors) == 1 and "Failing request req: MoRIIO READ" in errors[0]
    assert scheduler.take_failed_requests() == {"req"}
    assert scheduler.take_failed_requests() == set()
    # Freeing the refused request releases the prefill rank to rank, once.
    assert moriio_connector.REMOTE_DCP_KEY not in request.kv_transfer_params


def test_equal_dcp_pair_reads_rank_to_rank():
    scheduler = _decode_scheduler(dcp=DCP, interleave=1)
    request = _decode_request(70, _producer_params(70, interleave=1))
    matched, _ = scheduler.get_num_new_matched_tokens(request, 0)
    scheduler.update_state_after_alloc(request, _Blocks(DECODE_TABLE), matched)
    read = scheduler.build_connector_meta(SchedulerOutput.make_empty()).reqs_to_recv[
        "req"
    ]
    assert read.remote_dcp_size == 1 and read.read_sources is None
    assert read.local_block_ids[0] == DECODE_TABLE[3][:3]
    assert read.remote_block_ids[0] == PRODUCER_TABLE[3][:3]


def test_refused_request_is_failed_by_the_scheduler_hook():
    """The scheduler fails what the connector refused, once."""
    connector = moriio_connector.MoRIIOConnector.__new__(
        moriio_connector.MoRIIOConnector
    )
    connector.connector_scheduler = _decode_scheduler()
    request = _decode_request(70, _producer_params(70, interleave=1))
    assert connector.get_num_new_matched_tokens(request, 0) == (None, False)
    assert connector.take_failed_requests() == {"req"}
    assert connector.take_failed_requests() == set()


# ---------------------------------------------------------------------------
# ACK counting: a prefill rank frees only after every decode rank released.
# ---------------------------------------------------------------------------


def test_expected_ack_count():
    assert get_moriio_expected_ack_count(8, 8) == 1
    assert get_moriio_expected_ack_count(8, 8, readers=8) == 8
    assert get_moriio_expected_ack_count(4, 8) == 2
    with pytest.raises(ValueError):
        get_moriio_expected_ack_count(8, 8, readers=-1)


def test_producer_frees_after_the_eighth_release_only():
    set_role(ROLE.PRODUCER)
    wrapper = MoRIIOWrapper()
    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker.mode = MoRIIOMode.READ
    worker.is_producer = True
    worker.world_size = TP
    worker.moriio_wrapper = wrapper
    worker.transfer_id_to_request_id = {"tx": "req"}
    worker._pending_unmapped_acks = []
    worker._consumer_notification_counts = {}
    worker._completed_consumer_notifications = set()
    for i in range(TP):
        wrapper._handle_structured_message(
            {
                "type": "release",
                "transfer_id": "tx",
                "consumer_tp_size": TP,
                "readers": TP,
            }
        )
        done_sending, _ = worker.get_finished()
        # Freeing after fewer releases lets a slower decode rank read reused
        # blocks.
        assert done_sending == ({"req"} if i == TP - 1 else set()), i
    # A late duplicate does not free the request twice.
    wrapper._handle_structured_message(
        {"type": "release", "transfer_id": "tx", "consumer_tp_size": TP, "readers": TP}
    )
    assert worker.get_finished()[0] == set()


def test_release_without_readers_keeps_the_tp_rule():
    counts: dict = {}
    completed: set = set()
    assert (
        resolve_moriio_transfer_ack(
            MoRIIOTransferAck("tx", TP), TP, {"tx"}, counts, completed
        )
        == "tx"
    )


# ---------------------------------------------------------------------------
# Worker: 8 prefill + 8 decode ranks, byte-exact landing.
# ---------------------------------------------------------------------------

LAYERS = ("kda0", "kda1", "kda2", "mla", "indexer", "draft")
PAYLOAD_INDEX = {"mla": 0, "indexer": 0, "draft": 1, "kda0": 2, "kda1": 3, "kda2": 4}


def _layer_spec(name: str):
    if name in ("mla", "indexer"):
        return MLAAttentionSpec(
            block_size=BLOCK,
            num_kv_heads=1,
            head_size=8 if name == "mla" else 4,
            dtype=torch.bfloat16,
            dcp_sharded=True,
        )
    if name == "draft":
        return SlidingWindowSpec(
            block_size=BLOCK,
            num_kv_heads=1,
            head_size=2,
            dtype=torch.bfloat16,
            sliding_window=WINDOW,
            dcp_sharded=False,
        )
    return MambaSpec(
        block_size=BLOCK,
        shapes=(
            ((2 * KEY_DIM + V_HEADS * V_DIM) // TP, CONV_ROWS),
            (V_HEADS // TP, V_DIM, K_DIM),
        ),
        dtypes=(torch.uint8, torch.uint8),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )


def _global_dsa(computed: int) -> dict[str, torch.Tensor]:
    """Each prompt token's bytes in the two DCP-sharded layers."""
    gen = torch.Generator().manual_seed(1)
    return {
        name: torch.randint(
            1,
            255,
            (computed, _layer_spec(name).state_content_size_bytes),
            dtype=torch.uint8,
            generator=gen,
        )
        for name in ("mla", "indexer")
    }


class _Rank(SimpleNamespace):
    pass


def _build_rank(tp_rank: int, producer: bool, dsa: dict[str, torch.Tensor]):
    caches, regions, specs, buffers = {}, [], {}, {}
    gen = torch.Generator().manual_seed(100 + tp_rank)
    for name in LAYERS:
        spec = _layer_spec(name)
        specs[name] = spec
        buffer = torch.zeros(spec.page_size_bytes * NUM_BLOCKS, dtype=torch.uint8)
        buffers[name] = buffer
        if producer:
            # Rank-specific bytes everywhere a read must not come from.
            buffer.copy_(torch.randint(1, 255, buffer.shape, generator=gen))
        if isinstance(spec, MambaSpec):
            cache = buffer.view(NUM_BLOCKS, 1, 1, spec.page_size_bytes)
            conv, ssm = kda_conv_ssm(cache, spec)
            regions += [
                MoRIIOConnectorWorker._contiguous_byte_alias(conv),
                MoRIIOConnectorWorker._contiguous_byte_alias(ssm),
            ]
        else:
            strides = compute_layout_strides(spec, NUM_BLOCKS, 1, KVCacheLayout.LBNHC)[
                1:
            ]
            shape = (
                NUM_BLOCKS,
                spec.num_heads,
                spec.num_states,
                spec.state_content_size_bytes,
            )
            cache = torch.as_strided(buffer, shape, strides)
            regions.append(buffer)
        caches[name] = cache
    if producer:
        # The prefill's DCP rank tp_rank keeps its share of every DSA block.
        table = PRODUCER_TABLE[3]
        for name, tokens in dsa.items():
            for t in range(tokens.shape[0]):
                v, owner, slot = _slot_mapping_owner(t, BLOCK, DCP, BLOCK)
                if owner == tp_rank:
                    caches[name][table[v], 0, slot] = tokens[t]

    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    worker.tp_rank = tp_rank
    worker.world_size = TP
    worker.use_mla = True
    worker._has_mamba = True
    worker.model_config = SimpleNamespace(get_total_num_kv_heads=lambda: TP)
    worker.kv_caches = caches
    worker.num_blocks = NUM_BLOCKS
    worker.layer_to_spec = specs
    worker.layer_to_group = {
        "kda0": 0,
        "kda1": 1,
        "kda2": 2,
        "mla": 3,
        "indexer": 3,
        "draft": 4,
    }
    worker._grouped_hybrid_read = True
    worker._read_attention_group_ids = [3, 4]
    worker._read_payload_index_by_layer = dict(PAYLOAD_INDEX)
    worker._mamba_payload_index_by_layer = {
        name: PAYLOAD_INDEX[name] for name in ("kda0", "kda1", "kda2")
    }
    worker._num_mamba_transfer_groups = 3
    worker._conv_decomp = derive_mamba_conv_split(specs["kda0"], TP)
    worker.kv_layer_mr_offset = {}
    worker._mamba_offset_templates = {}
    worker._region_session_index = None
    worker.layer_name_to_local_kv_cache_metadata = {
        name: [b""] * (2 if isinstance(specs[name], MambaSpec) else 1)
        for name in LAYERS
    }
    worker._record_slice_layouts(caches)
    worker.shutdown = lambda: None
    return _Rank(
        tp_rank=tp_rank, caches=caches, regions=regions, buffers=buffers, worker=worker
    )


def _connect_tp_group(consumers: list) -> list:
    """A TP group over the decode ranks: broadcast copies from the source
    rank's cache. Returns the broadcasts as (receiving rank, source, bytes)."""
    by_rank = {consumer.tp_rank: consumer for consumer in consumers}
    calls: list = []
    for consumer in consumers:
        names = {
            buffer.untyped_storage().data_ptr(): name
            for name, buffer in consumer.buffers.items()
        }

        def broadcast(tensor, src, consumer=consumer, names=names):
            calls.append((consumer.tp_rank, src, tensor.numel()))
            if src != consumer.tp_rank:
                name = names[tensor.untyped_storage().data_ptr()]
                offset = tensor.storage_offset()
                source = by_rank[src].buffers[name]
                tensor.copy_(source[offset : offset + tensor.numel()])
            return tensor

        consumer.worker.tp_group = SimpleNamespace(cpu_group=None, broadcast=broadcast)
    return calls


class _Session:
    def __init__(self, local, remote, tp_rank):
        self.local, self.remote, self.tp_rank = local, remote, tp_rank


class _Status:
    def Succeeded(self):
        return True

    def Failed(self):
        return False


def _metadata(producer: _Rank, dcp: int, interleave: int) -> MoRIIOAgentMetadata:
    worker = producer.worker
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
        dcp_size=dcp,
        cp_kv_cache_interleave_size=interleave,
    )
    return msgspec.msgpack.decode(
        msgspec.msgpack.encode(metadata), type=MoRIIOAgentMetadata
    )


def _make_reader(consumer, producers, dcp=DCP, interleave=BLOCK):
    worker = consumer.worker
    released: list = []
    posted: list = []

    def get_built_session(engine_id: str):
        tp_rank = int(engine_id.rsplit("_tp", 1)[1])
        remote = producers[tp_rank]
        sessions = [
            _Session(local, region, tp_rank)
            for local, region in zip(consumer.regions, remote.regions, strict=True)
        ]
        return sessions, _metadata(remote, dcp, interleave)

    def read_remote_data(sizes, local_offsets, remote_offsets, session):
        posted.append((session.tp_rank, sum(sizes)))
        for size, local, remote in zip(sizes, local_offsets, remote_offsets):
            session.local[local : local + size] = session.remote[remote : remote + size]
        return _Status()

    def send_notify(transfer_id, host, port, message_type=None, message_fields=None):
        released.append((int(port) - NOTIFY_PORT, message_type, message_fields))

    worker.mode = MoRIIOMode.READ
    worker.is_producer = False
    worker.dp_rank = 0
    worker.moriio_config = SimpleNamespace(
        backend="rdma", transfer_timeout=30.0, recv_abort_timeout=600.0
    )
    worker._get_built_session = get_built_session
    worker.moriio_wrapper = SimpleNamespace(
        lock=threading.Lock(),
        read_remote_data=read_remote_data,
        send_notify=send_notify,
        poll_transfer_batch=lambda statuses: MoRIIOWrapper.poll_transfer_batch(
            None, statuses
        ),
        waiting_for_transfer_complete=lambda statuses, fail_fast=False: None,
    )
    worker._recving_transfers = defaultdict(dict)
    worker._recving_transfers_start = {}
    worker._recving_transfers_callback_addr = {}
    worker._recving_local_blocks = {}
    worker._reads_issued_this_step = []
    worker._invalid_block_ids = set()
    worker._fanout_broadcasts = None
    return released, posted


def _with_notify_port(read: ReqMeta) -> ReqMeta:
    read.remote_notify_port = NOTIFY_PORT
    read.remote_engine_id = "prefill:0"
    return read


@pytest.fixture(params=[False, True], ids=["broadcast", "direct"])
def direct(request, monkeypatch):
    monkeypatch.setenv("VLLM_MORIIO_DCP_FANOUT_DIRECT", "1" if request.param else "0")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **k: None)
    return request.param


@pytest.mark.parametrize(
    ("prompt", "local_hit"),
    [(2, 0), (BLOCK + 1, 0), (BLOCK * DCP + 2, 0), (70, 0), (70, 13), (70, 64)],
)
def test_eight_decode_ranks_land_every_byte(prompt, local_hit, direct):
    computed = prompt - 1
    dsa = _global_dsa(computed)
    producers = [_build_rank(p, True, dsa) for p in range(TP)]
    consumers = [_build_rank(d, False, dsa) for d in range(TP)]
    broadcasts = _connect_tp_group(consumers)
    read = _with_notify_port(_plan(prompt, local_hit))
    releases: dict[int, list] = defaultdict(list)
    skip = local_hit // BLOCK
    dsa_sources = {k % DCP for k in range(skip, -(-computed // BLOCK))}
    readers = [_make_reader(consumer, producers) for consumer in consumers]
    # Every rank posts its reads before any rank's broadcast, as the vote in
    # _finish_reads_this_step makes them.
    for consumer in consumers:
        consumer.worker._read_blocks_for_req("req", read)
    for consumer in consumers:
        consumer.worker._finish_reads_this_step()
    for consumer, (released, posted) in zip(consumers, readers):
        assert consumer.worker._pop_done_transfers() == {"tx"}
        for p, message_type, fields in released:
            releases[p].append((message_type, fields))
        r = consumer.tp_rank
        # DSA: every token past the hit, from whichever rank keeps it.
        for name, tokens in dsa.items():
            cache = consumer.caches[name]
            for t in range(skip * BLOCK, computed):
                block = DECODE_TABLE[3][t // BLOCK]
                assert torch.equal(cache[block, 0, t % BLOCK], tokens[t]), (name, t)
            for block in DECODE_TABLE[3][:skip]:
                assert not cache[block].any(), "a locally hit block was overwritten"
        # Draft window and KDA states: from the peer TP rank only.
        local, remote, _ = _expected_plan(prompt, local_hit)
        for d, p in zip(local[1], remote[1]):
            assert torch.equal(
                consumer.caches["draft"][d], producers[r].caches["draft"][p]
            )
        for i, name in enumerate(("kda0", "kda1", "kda2")):
            spec = _layer_spec(name)
            for got, want in zip(
                kda_conv_ssm(consumer.caches[name], spec),
                kda_conv_ssm(producers[r].caches[name], spec),
            ):
                assert torch.equal(got[DECODE_TABLE[i][0]], want[PRODUCER_TABLE[i][0]])
        # One batched read per (DSA layer, source rank) + draft + KDA conv/ssm.
        if direct:
            assert len(posted) == 2 * len(dsa_sources) + 1 + 3 * 2
        else:
            # Only the peer prefill rank: RDMA stays on this rank's rail.
            assert {tp for tp, _ in posted} == {r}
            assert len(posted) == 2 * (r in dsa_sources) + 1 + 3 * 2
    if direct:
        assert broadcasts == []
    else:
        num_blocks = -(-computed // BLOCK) - skip
        # At most one broadcast per block and DSA layer (separate caches
        # here; adjacent blocks of one source merge), from the rank that read
        # it, entered by all eight ranks.
        assert 0 < len(broadcasts) <= TP * num_blocks * len(dsa)
        assert len(broadcasts) % TP == 0
        assert {src for _, src, _ in broadcasts} == dsa_sources
    for p in range(TP):
        # Each prefill rank frees after the last decode rank that read it.
        assert len(releases[p]) == (TP if direct else 1)
        counts: dict = {}
        completed: set = set()
        resolved = [
            resolve_moriio_transfer_ack(
                MoRIIOTransferAck(
                    "tx", fields["consumer_tp_size"], fields.get("readers", 0)
                ),
                TP,
                {"tx"},
                counts,
                completed,
            )
            for message_type, fields in releases[p]
        ]
        assert resolved == [None] * (len(releases[p]) - 1) + ["tx"], p


def test_failed_read_on_one_rank_stops_every_broadcast(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
        TransferError,
    )

    monkeypatch.setenv("VLLM_MORIIO_DCP_FANOUT_DIRECT", "0")
    votes: list[int] = []

    def all_reduce(tensor, group=None, op=None):
        # Another rank's reads failed.
        votes.append(int(tensor.item()))
        tensor.fill_(0)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    dsa = _global_dsa(69)
    producers = [_build_rank(p, True, dsa) for p in range(TP)]
    consumer = _build_rank(1, False, dsa)
    broadcasts = _connect_tp_group([consumer])
    _make_reader(consumer, producers)
    consumer.worker._read_blocks_for_req("req", _with_notify_port(_plan(70, 0)))
    with pytest.raises(TransferError, match="another TP rank"):
        consumer.worker._finish_reads_this_step()
    assert votes == [1] and broadcasts == []
    assert consumer.worker._fanout_broadcasts is None


def test_read_bytes_log_has_per_source_bytes(monkeypatch, direct):
    monkeypatch.setenv("VLLM_MORIIO_LOG_READ_BYTES", "1")
    logged: list[str] = []
    monkeypatch.setattr(
        moriio_connector.logger, "info", lambda fmt, *a: logged.append(fmt % a)
    )
    dsa = _global_dsa(69)
    producers = [_build_rank(p, True, dsa) for p in range(TP)]
    consumer = _build_rank(0, False, dsa)
    _, posted = _make_reader(consumer, producers)
    consumer.worker._read_blocks_for_req("req", _with_notify_port(_plan(70, 0)))
    (line,) = [entry for entry in logged if entry.startswith("MoRIIO READ req=")]
    per_source: dict[int, int] = defaultdict(int)
    for tp_rank, nbytes in posted:
        per_source[tp_rank] += nbytes
    assert sorted(per_source) == (list(range(TP)) if direct else [0])
    assert "local_hit=0 external=69 read_bytes=" in line
    assert (
        "; from "
        + ", ".join(
            f"tp{tp} {nbytes / 1e6:.1f} MB" for tp, nbytes in sorted(per_source.items())
        )
        in line
    )


def test_aborted_fanout_read_releases_the_prefill_ranks_that_wait(direct):
    dsa = _global_dsa(69)
    producers = [_build_rank(p, True, dsa) for p in range(TP)]
    consumer = _build_rank(3, False, dsa)
    released, posted = _make_reader(consumer, producers)
    read = _with_notify_port(_plan(70, 0))
    read.local_block_ids = [[] for _ in read.local_block_ids]
    consumer.worker._read_blocks_for_req("req", read)
    assert posted == []
    if direct:
        assert sorted(p for p, _, _ in released) == list(range(TP))
        assert all(fields["readers"] == TP for _, _, fields in released)
    else:
        assert [(p, fields) for p, _, fields in released] == [
            (3, {"consumer_tp_size": TP})
        ]


@pytest.mark.parametrize(("dcp", "interleave"), [(1, 1), (8, 1), (4, BLOCK)])
def test_fanout_read_refuses_a_peer_whose_handshake_disagrees(dcp, interleave, direct):
    dsa = _global_dsa(69)
    producers = [_build_rank(p, True, dsa) for p in range(TP)]
    consumer = _build_rank(0, False, dsa)
    _make_reader(consumer, producers, dcp=dcp, interleave=interleave)
    with pytest.raises(MoRIIOError, match="handshake reports"):
        consumer.worker._read_blocks_for_req("req", _with_notify_port(_plan(70, 0)))


def test_eager_handshake_opens_the_sessions_the_reads_use(direct):
    from concurrent.futures import ThreadPoolExecutor

    from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
        MoRIIOConnectorMetadata,
    )

    dsa = _global_dsa(69)
    consumer = _build_rank(2, False, dsa)
    worker = consumer.worker
    dialed: list = []

    def handshake(host, port, tp_size, engine_id, dp_rank, tp_rank):
        dialed.append((engine_id, tp_rank))
        return set()

    worker._moriio_handshake = handshake
    worker._handshake_initiation_executor = ThreadPoolExecutor(1)
    worker._handshake_lock = threading.Lock()
    worker._eager_handshaked_engines = set()
    worker._remote_agents = {}
    worker.layer_name_to_remote_kv_cache_metadata = {}
    worker.moriio_config = SimpleNamespace(backend="rdma")
    worker.tp_group = SimpleNamespace(cpu_group=None)
    metadata = MoRIIOConnectorMetadata()
    read = _plan(70, 0)
    metadata.reqs_to_recv["req"] = read
    worker._eager_handshake_all_dp_ranks(metadata)
    worker._handshake_initiation_executor.shutdown()
    engine = f"{read.remote_host}:{read.remote_handshake_port}"
    tp_ranks = range(TP) if direct else [2]
    assert dialed == [(f"{engine}_dp0_tp{tp}", tp) for tp in tp_ranks]
    assert worker._eager_handshake_key(engine, True) in (
        worker._eager_handshaked_engines
    )
