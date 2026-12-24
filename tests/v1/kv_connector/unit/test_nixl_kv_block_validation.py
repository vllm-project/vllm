# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""kv_block_validation: the consumer must reject KV blocks whose producer-side
metadata entry does not name the content it expects.

The producer invalidates a block's entry before rewriting the block and
publishes the block hash after the forward pass that filled it; the consumer
reads the entries after the data, so a stale, reused or wrong block is caught.
"""

import ctypes
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    NixlConnector,
    NixlConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.kv_validation import (
    KVBlockMetaPool,
    KVBlockValidator,
    get_weight_version_digest,
    make_entries,
)
from vllm.forward_context import ForwardContext
from vllm.v1.kv_cache_interface import KVCacheConfig, MLAAttentionSpec

from .test_nixl_connector import FakeNixlConnectorWorker, FakeNixlWrapper
from .utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
    make_kv_cache_group,
)

BLOCK_SIZE = 16
NUM_BLOCKS = 32
_REMOTE = FakeNixlConnectorWorker.REMOTE_ENGINE_ID
_HASHES = [bytes([i]) * 32 for i in range(8)]


class CopyingFakeNixlWrapper(FakeNixlWrapper):
    """Fake NIXL that really copies between host buffers it may touch.

    Those are the buffers registered with it (the consumer's staging areas)
    and the ones a test allows (producer pools). KV data transfers stay
    no-ops: their descriptors address fake caches.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.copyable: list[tuple[int, int]] = []
        self.copyable_dlists: dict[int, np.ndarray] = {}
        self.copies: dict[int, list[tuple[int, int, int]]] = {}
        self.descriptors_posted = 0
        self.notifs: list[bytes] = []

    def allow(self, tensor: torch.Tensor) -> None:
        start = tensor.data_ptr()
        self.copyable.append((start, start + tensor.numel() * tensor.element_size()))

    def get_reg_descs(self, caches_data, memory_type: str) -> list:
        return list(caches_data)

    def register_memory(self, descs, backends) -> None:
        for base, size, *_ in descs:
            self.copyable.append((base, base + size))

    def _is_copyable(self, descs: np.ndarray) -> bool:
        return all(
            any(lo <= addr and addr + size <= hi for lo, hi in self.copyable)
            for addr, size, _ in descs
        )

    def prep_xfer_dlist(self, agent_name, descs, mem_type=None) -> int:
        handle = super().prep_xfer_dlist(agent_name, descs, mem_type)
        descs = np.asarray(descs)
        if descs.ndim == 2 and descs.shape[1] == 3 and self._is_copyable(descs):
            self.copyable_dlists[handle] = descs
        return handle

    def make_prepped_xfer(
        self,
        xfer_type: str,
        local_xfer_side_handle: int,
        local_block_descs_ids: list[int],
        remote_xfer_side_handle: int,
        remote_block_descs_ids: list[int],
        notif_msg: bytes | None = None,
    ) -> int:
        local, local_ids = local_xfer_side_handle, local_block_descs_ids
        remote, remote_ids = remote_xfer_side_handle, remote_block_descs_ids
        handle = super().make_prepped_xfer(
            xfer_type, local, local_ids, remote, remote_ids, notif_msg
        )
        if local in self.copyable_dlists and remote in self.copyable_dlists:
            pairs = []
            for i, j in zip(local_ids, remote_ids):
                dst, size, _ = self.copyable_dlists[local][i]
                src, remote_size, _ = self.copyable_dlists[remote][j]
                assert size == remote_size
                pairs.append((int(dst), int(src), int(size)))
            self.copies[handle] = pairs
        return handle

    def transfer(self, handle: int) -> str:
        pairs = self.copies.pop(handle, [])
        self.descriptors_posted += len(pairs)
        for dst, src, size in pairs:
            ctypes.memmove(dst, src, size)
        return "PROC"

    def send_notif(self, agent_name: str, notif_msg: bytes) -> None:
        self.notifs.append(notif_msg)


def _producer_meta(scheduler):
    output = scheduler.schedule()
    meta = output.kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    return output, meta


def test_producer_invalidates_new_blocks_and_publishes_filled_ones():
    """Fresh blocks are invalidated before the forward pass that writes them and
    published once full, chunk by chunk; prefix hits keep their entries."""
    vllm_config = create_vllm_config(
        block_size=BLOCK_SIZE,
        max_num_batched_tokens=64,
        kv_connector_extra_config={"kv_block_validation": "enforce"},
        kv_role="kv_producer",
    )
    scheduler = create_scheduler(vllm_config)
    first = create_request(num_tokens=100, common_prefix_len=64, max_tokens=4)
    scheduler.add_request(first)

    # Chunk 1 computes tokens [0, 64): allocates and fills blocks 0-3.
    output, meta = _producer_meta(scheduler)
    blocks = scheduler.kv_cache_manager.get_block_ids(first.request_id)[0]
    assert meta.kv_meta_invalidate == blocks[:4]
    assert meta.kv_meta_publish_ids == blocks[:4]
    assert meta.kv_meta_publish_hashes == first.block_hashes[:4]
    scheduler.update_from_output(output, create_model_runner_output([first]))

    # Chunk 2 computes [64, 100): allocates blocks 4-6 and fills 4-5. The
    # partial block 6 has no hash yet.
    output, meta = _producer_meta(scheduler)
    blocks = scheduler.kv_cache_manager.get_block_ids(first.request_id)[0]
    assert meta.kv_meta_invalidate == blocks[4:7]
    assert meta.kv_meta_publish_ids == blocks[4:6]
    assert meta.kv_meta_publish_hashes == first.block_hashes[4:6]
    scheduler.update_from_output(output, create_model_runner_output([first]))

    # A request sharing the first 64 tokens hits blocks 0-3 in the prefix
    # cache: their entries are kept, only its own blocks are invalidated.
    second = create_request(num_tokens=80, common_prefix_len=64, max_tokens=4)
    scheduler.add_request(second)
    _, meta = _producer_meta(scheduler)
    shared = scheduler.kv_cache_manager.get_block_ids(second.request_id)[0]
    assert shared[:4] == blocks[:4]
    assert set(shared[4:]) <= set(meta.kv_meta_invalidate)
    assert not set(shared[:4]) & set(meta.kv_meta_invalidate)
    assert shared[4] in meta.kv_meta_publish_ids


def test_dcp_producer_publishes_blocks_spanning_every_dcp_rank():
    """Under DCP a block hash covers the block of each of the DCP ranks, so
    a block is published only once the tokens of all of them are computed."""
    dcp_size = 2
    vllm_config = create_vllm_config(
        block_size=BLOCK_SIZE,
        max_num_batched_tokens=64,
        kv_connector_extra_config={"kv_block_validation": "enforce"},
        kv_role="kv_producer",
    )
    vllm_config.parallel_config.decode_context_parallel_size = dcp_size
    span = BLOCK_SIZE * dcp_size
    spec = MLAAttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=16, dtype=torch.bfloat16
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group(["layer0"], spec)],
        hash_block_size=span,
    )
    scheduler = create_scheduler(
        vllm_config, kv_cache_config=kv_cache_config, scheduler_block_size=span
    )
    request = create_request(num_tokens=100, block_size=span, max_tokens=4)
    scheduler.add_request(request)

    # Chunk 1 computes tokens [0, 64): blocks 0-1.
    output, meta = _producer_meta(scheduler)
    assert meta.kv_meta_publish_hashes == request.block_hashes[:2]
    scheduler.update_from_output(output, create_model_runner_output([request]))

    # Chunk 2 computes [64, 100): block 2; partial block 3 has no hash.
    _, meta = _producer_meta(scheduler)
    blocks = scheduler.kv_cache_manager.get_block_ids(request.request_id)[0]
    assert meta.kv_meta_invalidate == blocks[2:4]
    assert meta.kv_meta_publish_ids == blocks[2:3]
    assert meta.kv_meta_publish_hashes == request.block_hashes[2:3]


@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
    CopyingFakeNixlWrapper,
)
def test_prefix_cache_reset_invalidates_every_producer_entry(dist_init):
    """Free blocks keep their entries; a reset (e.g. after a weight update)
    must stop them from validating, and new publishes carry the new weights."""
    vllm_config = create_vllm_config(
        block_size=BLOCK_SIZE,
        kv_connector_extra_config={"kv_block_validation": "enforce"},
        kv_role="kv_producer",
    )
    kv_cache_config = make_kv_cache_config(block_size=BLOCK_SIZE, num_blocks=NUM_BLOCKS)
    scheduler = create_scheduler(vllm_config)
    worker = FakeNixlConnectorWorker(
        vllm_config, "engine", hand_shake_latency=0, kv_cache_config=kv_cache_config
    )
    worker._setup_kv_validation(torch.device("cpu"))
    pool = worker._kv_meta_pool
    assert pool is not None
    pool.write([3, 4], make_entries(_HASHES[:2]))

    assert scheduler.connector is not None
    scheduler.connector.set_weight_version("v2")
    assert scheduler.reset_prefix_cache(reset_connector=True)
    request = create_request(num_tokens=BLOCK_SIZE * 2, max_tokens=4)
    scheduler.add_request(request)
    _, meta = _producer_meta(scheduler)
    worker.apply_kv_meta_before_forward(meta)
    assert not pool.entries.any()

    worker.apply_kv_meta_after_forward(meta)
    blocks = scheduler.kv_cache_manager.get_block_ids(request.request_id)[0]
    expected = make_entries(request.block_hashes[:2], get_weight_version_digest("v2"))
    assert torch.equal(pool.entries[blocks[:2]], torch.from_numpy(expected))

    # The reset is applied once.
    _, meta = _producer_meta(scheduler)
    assert not meta.kv_meta_invalidate_all


@pytest.fixture
def entries_pair():
    """A producer pool and a consumer validator connected by a copying fake."""
    nixl = CopyingFakeNixlWrapper("agent")
    producer = KVBlockMetaPool(NUM_BLOCKS, torch.device("cpu"))
    consumer = KVBlockMetaPool(NUM_BLOCKS, torch.device("cpu"))
    validator = KVBlockValidator(
        nixl, [], "enforce", "id", NUM_BLOCKS, "DRAM", pool=consumer
    )
    nixl.allow(producer.entries)
    validator.add_remote(
        _REMOTE, 0, "remote", producer.entries.data_ptr(), NUM_BLOCKS, 0, "id"
    )
    return nixl, producer, consumer, validator


def _validate(validator, remote_ids, expected_hashes, local_ids=(1, 2)):
    validator.add_read(
        "req", _REMOTE, 0, 0, list(local_ids), remote_ids, expected_hashes
    )
    for handle in validator.post("req"):
        validator.nixl_wrapper.transfer(handle)
    return validator.finish("req")


def test_validator_accepts_blocks_holding_the_expected_content(entries_pair):
    _, producer, consumer, validator = entries_pair
    producer.write([5, 6], make_entries(_HASHES[:2]))

    assert _validate(validator, [5, 6], _HASHES[:2]) == 0
    # The received blocks are now valid sources themselves.
    assert torch.equal(consumer.entries[[1, 2]], producer.entries[[5, 6]])


@pytest.mark.parametrize("reused", [False, True])
def test_validator_rejects_stale_or_reused_blocks(entries_pair, reused):
    """Block 6 was reallocated after the producer published it: its entry is
    INVALID mid-rewrite, or names the new content afterwards."""
    _, producer, consumer, validator = entries_pair
    producer.write([5, 6], make_entries(_HASHES[:2]))
    producer.invalidate([6])
    if reused:
        producer.write([6], make_entries([_HASHES[7]]))

    assert _validate(validator, [5, 6], _HASHES[:2]) == 1
    assert not consumer.entries[[1, 2]].any()


def test_validator_rejects_blocks_computed_with_other_weights(entries_pair):
    """Same tokens, same hashes, but the producer computed the KV before the
    consumer's weight update."""
    _, producer, _, validator = entries_pair
    producer.write([5, 6], make_entries(_HASHES[:2], get_weight_version_digest("v1")))

    validator.weight_version = get_weight_version_digest("v2")
    assert _validate(validator, [5, 6], _HASHES[:2]) == 2
    validator.weight_version = get_weight_version_digest("v1")
    assert _validate(validator, [5, 6], _HASHES[:2]) == 0


@pytest.mark.parametrize(
    "clusters,descriptors",
    [
        # Long prompts on a fragmented cache: nearby blocks in a few clusters.
        ([(100, 40), (180, 30), (700, 50)], 2),
        # Blocks too far apart to span: one descriptor each.
        ([(i * 100, 1) for i in range(8)], 8),
    ],
)
def test_validator_reads_nearby_blocks_as_spans(clusters, descriptors):
    """Nearby remote entries are read as whole spans, whatever the local
    blocks; entries between them do not affect the result, and a stale block
    inside a span is still caught."""
    num_blocks = 1024
    nixl = CopyingFakeNixlWrapper("agent")
    producer = KVBlockMetaPool(num_blocks, torch.device("cpu"))
    validator = KVBlockValidator(nixl, [], "enforce", "id", num_blocks, "DRAM")
    nixl.allow(producer.entries)
    validator.add_remote(
        _REMOTE, 0, "remote", producer.entries.data_ptr(), num_blocks, 0, "id"
    )
    # Every other remote block of each cluster in no particular order, read
    # into scattered local blocks.
    rng = np.random.default_rng(0)
    remote_ids = [start + 2 * i for start, n in clusters for i in range(n // 2 + 1)]
    remote_ids = [int(i) for i in rng.permutation(remote_ids)]
    local_ids = list(rng.permutation(num_blocks)[: len(remote_ids)])
    hashes = [i.to_bytes(32, "little") for i in range(len(remote_ids))]
    producer.write(remote_ids, make_entries(hashes))
    stale = len(remote_ids) // 2
    producer.invalidate([remote_ids[stale]])

    # More rounds than the span arena holds at once: each frees its slice.
    for _ in range(16):
        nixl.descriptors_posted = 0
        validator.add_read(
            "req", _REMOTE, 0, 0, [int(i) for i in local_ids], remote_ids, hashes
        )
        for handle in validator.post("req"):
            validator.nixl_wrapper.transfer(handle)
        assert nixl.descriptors_posted == descriptors
        assert validator.finish("req") == 1


def test_validator_skips_peers_hashing_differently():
    nixl = CopyingFakeNixlWrapper("agent")
    validator = KVBlockValidator(nixl, [], "enforce", "id", NUM_BLOCKS, "DRAM")
    validator.add_remote(_REMOTE, 0, "remote", 1234, NUM_BLOCKS, 0, "other-id")
    validator.add_remote(_REMOTE, 1, "remote", None, 0, 0, None)
    assert not validator.supports(_REMOTE, 0)
    assert not validator.supports(_REMOTE, 1)


@pytest.mark.parametrize("kv_role", ["kv_producer", "kv_consumer", "kv_both"])
def test_only_producers_keep_a_pool(dist_init, kv_role):
    """A consumer's blocks are never read, so it validates but keeps no pool;
    a producer keeps the pool but has nothing to validate."""
    vllm_config = create_vllm_config(
        block_size=BLOCK_SIZE,
        kv_connector_extra_config={"kv_block_validation": "enforce"},
        kv_role=kv_role,
    )
    kv_cache_config = make_kv_cache_config(block_size=BLOCK_SIZE, num_blocks=NUM_BLOCKS)
    producer = kv_role != "kv_consumer"
    consumer = kv_role != "kv_producer"

    scheduler = NixlConnector(vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config)
    assert scheduler.connector_scheduler is not None
    assert (scheduler.connector_scheduler._kv_meta_tracker is not None) is producer
    scheduler.shutdown()

    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
        CopyingFakeNixlWrapper,
    ):
        worker = FakeNixlConnectorWorker(
            vllm_config,
            "engine",
            hand_shake_latency=0,
            kv_cache_config=kv_cache_config,
        )
    pool_addr = worker._setup_kv_validation(torch.device("cpu"))
    assert (pool_addr is not None) is producer
    assert (worker._kv_meta_pool is not None) is producer
    assert (worker._kv_validator is not None) is consumer


def _make_connector(mode: str):
    vllm_config = create_vllm_config(
        block_size=BLOCK_SIZE, kv_connector_extra_config={"kv_block_validation": mode}
    )
    kv_cache_config = make_kv_cache_config(block_size=BLOCK_SIZE, num_blocks=NUM_BLOCKS)
    connector = NixlConnector(vllm_config, KVConnectorRole.WORKER, kv_cache_config)
    worker = FakeNixlConnectorWorker(
        vllm_config,
        connector.engine_id,
        hand_shake_latency=0,
        kv_cache_config=kv_cache_config,
    )
    connector.connector_worker = worker
    remote_agents, _ = worker._nixl_handshake(
        host="localhost", port=1234, remote_tp_size=1, expected_engine_id=_REMOTE
    )
    worker._remote_agents[_REMOTE] = remote_agents
    worker._setup_kv_validation(torch.device("cpu"))
    # The fake handshake carries no metadata pool: attach the producer's.
    producer = KVBlockMetaPool(NUM_BLOCKS, torch.device("cpu"))
    assert worker._kv_validator is not None
    worker.nixl_wrapper.allow(producer.entries)
    worker._kv_validator.add_remote(
        _REMOTE,
        0,
        remote_agents[(0, 0)],
        producer.entries.data_ptr(),
        NUM_BLOCKS,
        0,
        worker._kv_validator.identity,
    )
    return connector, worker, producer


def _recv(
    connector,
    weight_version: str = "default",
    while_reading=None,
    remote_block_ids=(20, 21),
    expected_hashes=_HASHES[:2],
):
    meta = NixlConnectorMetadata()
    meta.kv_weight_version = get_weight_version_digest(weight_version)
    meta.add_new_req_to_recv(
        request_id="req",
        local_block_ids=([10, 11],),
        kv_transfer_params={
            "do_remote_prefill": True,
            "remote_block_ids": (list(remote_block_ids),),
            "remote_engine_id": _REMOTE,
            "remote_request_id": "prefill-req",
            "remote_host": "localhost",
            "remote_port": 1234,
            "tp_size": 1,
        },
        awaiting_kvs=True,
    )
    req = meta.reqs_to_recv["req"]
    req.kv_expected_hashes = list(expected_hashes)
    meta.kv_meta_invalidate = [10, 11]
    connector.bind_connector_metadata(meta)
    ctx = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    connector.start_load_kv(ctx)
    if while_reading is not None:
        # The data READ is posted; the metadata read is not yet.
        while_reading()
    return connector.connector_worker.get_transfer_results()


@pytest.mark.parametrize(
    "mode,stale,decoder_weights,mismatch,failed",
    [
        ("enforce", False, "default", False, False),
        ("enforce", True, "default", True, True),
        ("log", True, "default", True, False),
        ("enforce", False, "v2", True, True),
    ],
)
@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
    CopyingFakeNixlWrapper,
)
def test_pull_validates_before_reporting_the_recv(
    dist_init, mode, stale, decoder_weights, mismatch, failed
):
    """The producer is notified only after the metadata read; an "enforce"
    mismatch, including KV computed with other weights, becomes a failed recv,
    following kv_load_failure_policy."""
    connector, worker, producer = _make_connector(mode)
    producer.write([20, 21], make_entries(_HASHES[:2]))
    if stale:
        producer.invalidate([21])

    result = _recv(connector, decoder_weights)

    assert "req" in result.finished_recving
    assert ("req" in result.failed_recving) is failed
    assert worker.nixl_wrapper.notifs == [b"prefill-req:1"]
    assert worker.xfer_stats.data["num_kv_block_validation_failures"] == (
        [1] if mismatch else []
    )
    # Metadata reads are not KV transfers.
    assert worker.xfer_stats.num_successful_transfers == 1


@pytest.mark.parametrize("stale", [False, True])
@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
    CopyingFakeNixlWrapper,
)
def test_pull_after_a_local_prefix_hit_validates_the_blocks_read(dist_init, stale):
    """With the first block in the consumer's prefix cache, its two blocks are
    read from the producer's last two and must hold the next two hashes."""
    connector, worker, producer = _make_connector("enforce")
    producer.write([19, 20, 21], make_entries(_HASHES[:3]))
    if stale:
        producer.invalidate([21])

    result = _recv(
        connector, remote_block_ids=(19, 20, 21), expected_hashes=_HASHES[1:3]
    )

    assert ("req" in result.failed_recving) is stale
    assert worker.xfer_stats.data["num_kv_block_validation_failures"] == (
        [1] if stale else []
    )


@pytest.mark.parametrize("republished", [False, True])
@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
    CopyingFakeNixlWrapper,
)
def test_pull_rejects_blocks_reused_while_the_data_read_is_in_flight(
    dist_init, republished
):
    """P frees and reuses a block after D posted its one-sided READ (a lease
    or notification-count bug on P): the READ may return the new request's KV,
    so the metadata read that follows the data must catch it, whether P is
    still rewriting the block or has already published the new content."""
    connector, worker, producer = _make_connector("enforce")
    producer.write([20, 21], make_entries(_HASHES[:2]))

    def reuse_block_21():
        producer.invalidate([21])
        if republished:
            producer.write([21], make_entries([_HASHES[7]]))

    result = _recv(connector, while_reading=reuse_block_21)

    assert "req" in result.finished_recving
    assert "req" in result.failed_recving
    assert worker.xfer_stats.data["num_kv_block_validation_failures"] == [1]


@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
    CopyingFakeNixlWrapper,
)
def test_checkpoint_restore_moves_the_validator_to_the_new_agent(dist_init):
    """A restored worker's metadata reads go through its new agent: the old
    one's staging registrations and remotes do not survive the restore."""
    connector, worker, producer = _make_connector("enforce")
    producer.write([20, 21], make_entries(_HASHES[:2]))
    source_agent = worker.nixl_wrapper

    worker.kv_transfer_config.engine_id = "restored"
    worker.checkpoint_restore()

    agent = worker.nixl_wrapper
    validator = worker._kv_validator
    assert agent is not source_agent and validator is not None
    agent.allow(producer.entries)
    validator.add_remote(
        _REMOTE,
        0,
        "peer",
        producer.entries.data_ptr(),
        NUM_BLOCKS,
        0,
        validator.identity,
    )
    assert _validate(validator, [20, 21], _HASHES[:2]) == 0
    assert agent.descriptors_posted > 0


class BrokenMetaReadNixl(CopyingFakeNixlWrapper):
    """A fake NIXL whose KV block metadata read fails, at post or at completion.

    The metadata read's local side is a consumer staging area, which the copying
    fake knows because `register_memory` saw it; the KV data read's local side is
    a (fake) cache it does not.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fail_at: str | None = None
        self.meta_read_handles: set[int] = set()

    def make_prepped_xfer(
        self,
        xfer_type: str,
        local_xfer_side_handle: int,
        local_block_descs_ids: list[int],
        remote_xfer_side_handle: int,
        remote_block_descs_ids: list[int],
        notif_msg: bytes | None = None,
    ) -> int:
        meta_read = local_xfer_side_handle in self.copyable_dlists
        if meta_read and self.fail_at == "post":
            raise RuntimeError("NIXL cannot post the KV block metadata read")
        handle = super().make_prepped_xfer(
            xfer_type,
            local_xfer_side_handle,
            local_block_descs_ids,
            remote_xfer_side_handle,
            remote_block_descs_ids,
            notif_msg,
        )
        if meta_read:
            self.meta_read_handles.add(handle)
        return handle

    def check_xfer_state(self, handle: int) -> str:
        if self.fail_at == "read" and handle in self.meta_read_handles:
            return "ERR"
        return super().check_xfer_state(handle)


@pytest.mark.parametrize("mode,failed", [("enforce", True), ("log", False)])
@pytest.mark.parametrize("fail_at", ["post", "read"])
@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
    BrokenMetaReadNixl,
)
def test_pull_serves_a_failed_metadata_read_by_mode(dist_init, mode, failed, fail_at):
    """A metadata read that cannot be posted or never completes says nothing about
    the KV blocks: they landed, so the producer is notified either way. What an
    unvalidated read means is the mode's call: "log" serves the request, "enforce"
    fails it (a mode that promises validation cannot serve one), and neither
    counts a failed KV transfer."""
    connector, worker, producer = _make_connector(mode)
    producer.write([20, 21], make_entries(_HASHES[:2]))
    worker.nixl_wrapper.fail_at = fail_at

    result = _recv(connector)

    assert "req" in result.finished_recving
    assert ("req" in result.failed_recving) is failed
    # The blocks were read, so the producer may free them now.
    assert worker.nixl_wrapper.notifs == [b"prefill-req:1"]
    stats = worker.xfer_stats.data
    assert stats["num_failed_transfers"] == []
    assert stats["num_kv_block_validation_failures"] == []
    assert worker.xfer_stats.num_successful_transfers == 1
    # Nothing is left to poll or release for the abandoned read.
    assert worker._recving_transfers == {}
    assert worker._kv_meta_handles == set()
    assert worker._kv_validator is not None
    assert worker._kv_validator.has_pending("req") is False
    assert worker._kv_validator.is_posted("req") is False
