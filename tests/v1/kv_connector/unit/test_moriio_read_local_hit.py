# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoRIIO grouped hybrid READ (Mamba + several attention groups) on a decode
with a local prefix-cache hit.

The KV layout mirrors Kimi-K3.1 with DSpark: three KDA Mamba groups, one
DCP-sharded full-attention group (DSA MLA + indexer) and a replicated
sliding-window draft group. Full-attention blocks below the local hit are not
read again; the draft window and the recurrent state always are.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1 import ssm_conv_transfer_utils
from vllm.distributed.kv_transfer.kv_connector.v1.moriio import moriio_connector
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    ReqMeta,
    get_role,
    set_role,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_layout import (
    num_locally_cached_read_blocks,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)

from .test_moriio_hetero_tp_write import (
    MODELS,
    NUM_BLOCKS,
    _global_state,
    _mamba_shard,
)
from .test_moriio_read_tp import LAYOUTS, _make_reader, _ranks

pytestmark = pytest.mark.cpu_test

BLOCK = 4
WINDOW = 8
PROMPT = 70
# The producer computes one token less; so does the consumer's READ span.
COMPUTED = PROMPT - 1
NUM_TABLE_BLOCKS = 20
PRODUCER_TABLE = [
    [300],
    [301],
    [302],
    list(range(100, 100 + NUM_TABLE_BLOCKS)),
    list(range(200, 200 + NUM_TABLE_BLOCKS)),
]
DECODE_TABLE = [
    [600],
    [601],
    [602],
    list(range(400, 400 + NUM_TABLE_BLOCKS)),
    list(range(500, 500 + NUM_TABLE_BLOCKS)),
]
SWA_START = (COMPUTED - (WINDOW - 1)) // BLOCK
SWA_END = -(-COMPUTED // BLOCK)


@pytest.fixture(autouse=True)
def _restore_role():
    role = get_role()
    yield
    set_role(role)


def _swa_spec():
    return SlidingWindowSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.bfloat16,
        sliding_window=WINDOW,
        dcp_sharded=False,
    )


def _dsa_spec():
    def mla(head_size):
        return MLAAttentionSpec(
            block_size=BLOCK,
            num_kv_heads=1,
            head_size=head_size,
            dtype=torch.bfloat16,
            dcp_sharded=True,
        )

    return UniformTypeKVCacheSpecs(
        block_size=BLOCK, kv_cache_specs={"mla": mla(8), "indexer": mla(4)}
    )


def _kv_cache_config():
    mamba = MambaSpec(
        block_size=16,
        shapes=((1, 1), (1, 1)),
        dtypes=(torch.float32, torch.float32),
        mamba_cache_mode="align",
    )
    groups = [
        *(
            SimpleNamespace(
                enable_kv_transfer=True, layer_names=[f"kda{i}"], kv_cache_spec=mamba
            )
            for i in range(3)
        ),
        SimpleNamespace(
            enable_kv_transfer=True,
            layer_names=["mla", "indexer"],
            kv_cache_spec=_dsa_spec(),
        ),
        SimpleNamespace(
            enable_kv_transfer=True, layer_names=["draft"], kv_cache_spec=_swa_spec()
        ),
    ]
    config = SimpleNamespace(kv_cache_groups=groups)
    config.transfer_groups = tuple(groups)
    config.select_transfer_block_ids = lambda block_ids: tuple(block_ids)
    return config


def _vllm_config(dcp_size: int, producer: bool):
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
            tensor_parallel_size=1,
            decode_context_parallel_size=dcp_size,
            data_parallel_rank=0,
            data_parallel_size_local=1,
            data_parallel_size=1,
        ),
    )


def _scheduler(dcp_size: int, producer: bool):
    return moriio_connector.MoRIIOConnectorScheduler(
        _vllm_config(dcp_size, producer), "engine", _kv_cache_config()
    )


class _Blocks:
    def __init__(self, groups):
        self._groups = groups

    def get_block_ids(self):
        return self._groups


def _producer_blocks(dcp_size: int) -> list[list[int]]:
    """What the prefill's request_finished hands the decode."""
    return _scheduler(dcp_size, producer=True).grouped_read_blocks(
        SimpleNamespace(num_prompt_tokens=COMPUTED), PRODUCER_TABLE
    )


def _plan(dcp_size: int, local_hit: int, external: int | None = None):
    """(local, remote) block lists the decode's worker reads, per payload group."""
    remote = _producer_blocks(dcp_size)
    scheduler = _scheduler(dcp_size, producer=False)
    request = SimpleNamespace(
        request_id="req",
        num_prompt_tokens=PROMPT,
        kv_transfer_params={
            "do_remote_prefill": True,
            "transfer_id": "tx",
            "remote_engine_id": "prefill",
            "remote_block_ids": remote,
            "remote_host": "127.0.0.1",
            "remote_handshake_port": 6000,
            "remote_notify_port": 6001,
        },
    )
    matched, is_async = scheduler.get_num_new_matched_tokens(request, local_hit)
    assert (matched, is_async) == (COMPUTED - local_hit, False)
    scheduler.update_state_after_alloc(
        request, _Blocks(DECODE_TABLE), matched if external is None else external
    )
    meta = scheduler.build_connector_meta(SchedulerOutput.make_empty())
    read = meta.reqs_to_recv["req"]
    return read.local_block_ids, read.remote_block_ids, read


def _full_plan(dcp_size: int, skip: int):
    end = -(-COMPUTED // (BLOCK * dcp_size))
    local = [
        DECODE_TABLE[3][skip:end],
        DECODE_TABLE[4][SWA_START:SWA_END],
        [600],
        [601],
        [602],
    ]
    remote = [
        PRODUCER_TABLE[3][skip:end],
        PRODUCER_TABLE[4][SWA_START:SWA_END],
        [300],
        [301],
        [302],
    ]
    return local, remote


@pytest.mark.parametrize(
    ("dcp_size", "local_hit"),
    [(1, 0), (1, 4), (1, 32), (1, 34), (1, 64), (8, 0), (8, 32), (8, 40), (8, 64)],
)
def test_read_skips_full_attention_blocks_of_the_local_hit(dcp_size, local_hit):
    local, remote, _ = _plan(dcp_size, local_hit)
    skip = local_hit // (BLOCK * dcp_size)
    assert (local, remote) == _full_plan(dcp_size, skip)
    # The producer's table is untouched: the decode reads a suffix of it.
    assert remote[0] == _producer_blocks(dcp_size)[0][skip:]


@pytest.mark.parametrize("dcp_size", [1, 8])
def test_no_local_hit_reads_every_prompt_block(dcp_size):
    local, remote, _ = _plan(dcp_size, 0)
    consumer = _scheduler(dcp_size, producer=False)
    assert local == consumer.grouped_read_blocks(
        SimpleNamespace(num_prompt_tokens=PROMPT), DECODE_TABLE
    )
    assert remote == _producer_blocks(dcp_size)


def test_draft_window_overlapping_the_hit_is_read_whole():
    """The hit ends past the draft window's first block: the window still comes
    whole from the prefill, as the draft's own hit may lag."""
    local_hit = 64
    assert local_hit // BLOCK > SWA_START
    local, remote, _ = _plan(1, local_hit)
    assert local[1] == DECODE_TABLE[4][SWA_START:SWA_END]
    assert remote[1] == PRODUCER_TABLE[4][SWA_START:SWA_END]
    assert local[0] == DECODE_TABLE[3][16:SWA_END]


@pytest.mark.parametrize("dcp_size", [1, 8])
def test_skip_can_be_turned_off(dcp_size, monkeypatch):
    monkeypatch.setenv("VLLM_MORIIO_READ_SKIP_LOCAL_HIT", "0")
    local, remote, _ = _plan(dcp_size, 64)
    assert (local, remote) == _full_plan(dcp_size, 0)


def test_read_covers_every_external_token():
    """More external tokens than prompt - hit: the read starts at the
    external range, never past it."""
    local, remote, _ = _plan(1, 64, external=COMPUTED - 32)
    assert (local, remote) == _full_plan(1, 8)


def test_complete_local_hit_reads_only_recurrent_state():
    local, remote, _ = _plan(1, COMPUTED)
    assert local == [[], [], [600], [601], [602]]
    assert remote == _producer_blocks(1)


def test_read_tokens_reach_the_worker_only_when_logging(monkeypatch):
    *_, read = _plan(8, 32)
    assert read.read_tokens is None
    monkeypatch.setenv("VLLM_MORIIO_LOG_READ_BYTES", "1")
    *_, read = _plan(8, 32)
    assert tuple(read.read_tokens) == (PROMPT, 32, COMPUTED - 32)


@pytest.mark.parametrize(
    ("spec", "dcp_size", "local_hit", "expected"),
    [
        (_dsa_spec(), 1, 0, 0),
        (_dsa_spec(), 1, -3, 0),
        (_dsa_spec(), 1, 9, 2),
        (_dsa_spec(), 8, 31, 0),
        (_dsa_spec(), 8, 64, 2),
        (
            FullAttentionSpec(
                block_size=BLOCK,
                num_kv_heads=1,
                head_size=8,
                dtype=torch.bfloat16,
                dcp_sharded=False,
            ),
            8,
            64,
            16,
        ),
        (_swa_spec(), 1, 64, 0),
    ],
)
def test_locally_cached_read_blocks(spec, dcp_size, local_hit, expected):
    assert num_locally_cached_read_blocks(spec, local_hit, dcp_size) == expected


@pytest.fixture
def _conv_dim_first(monkeypatch):
    monkeypatch.setattr(
        ssm_conv_transfer_utils, "is_conv_state_dim_first", lambda: True
    )


def _count_posted_bytes(wrapper) -> list[int]:
    posted: list[int] = []
    read = wrapper.read_remote_data

    def counting_read(sizes, local, remote, session):
        posted.append(sum(sizes))
        return read(sizes, local, remote, session)

    wrapper.read_remote_data = counting_read
    return posted


@pytest.mark.usefixtures("_conv_dim_first")
@pytest.mark.parametrize("tp", [1, 2])
def test_trimmed_read_lands_suffix_and_logs_bytes(tp, monkeypatch):
    """The decode block holding the hit is left alone; the rest lands, and TP
    rank 0 logs what it read per group."""
    monkeypatch.setenv("VLLM_MORIIO_LOG_READ_BYTES", "1")
    logged: list[str] = []
    monkeypatch.setattr(
        moriio_connector.logger,
        "info",
        lambda fmt, *args: logged.append(fmt % args),
    )
    heads, layers = MODELS["mla_hybrid"]
    state = _global_state(layers, heads)
    producers, consumers = _ranks("mla_hybrid", tp, tp, True, LAYOUTS[0], state)
    for consumer in consumers:
        _make_reader(consumer, producers, "xgmi")
        posted = _count_posted_bytes(consumer.worker.moriio_wrapper)
        logged.clear()
        consumer.worker._read_blocks_for_req(
            "req",
            ReqMeta(
                transfer_id="t",
                # Decode blocks [5, 2] / prefill [1, 4]: block 5 is the local hit.
                local_block_ids=[[2], [3]],
                remote_block_ids=[[4], [2]],
                remote_host="prefill",
                remote_port=0,
                remote_handshake_port=0,
                remote_notify_port=30000,
                remote_engine_id="prefill:0",
                tp_size=tp,
                remote_dp_size=1,
                read_tokens=(9, 4, 4),
            ),
        )
        assert consumer.worker._pop_done_transfers() == {"t"}
        mla = consumer.caches["mla0"]
        assert torch.equal(mla[2], state["mla0"][4])
        assert not mla[5].any()
        kda = consumer.caches["kda0"].view(NUM_BLOCKS, -1)
        conv, ssm = _mamba_shard(state["kda0"][2], consumer.tp_rank, tp)
        assert torch.equal(kda[3, : conv.numel() + ssm.numel()], torch.cat([conv, ssm]))
        if consumer.tp_rank:
            assert logged == []
            continue
        (line,) = logged
        total = sum(posted)
        assert f"prompt=9 local_hit=4 external=4 read_bytes={total} " in line
        assert "g0 MLAAttentionSpec x1: 1 blocks" in line
        assert "g1 MambaSpec x1: 1 blocks" in line
        assert consumer.worker._read_bytes_tally is None
