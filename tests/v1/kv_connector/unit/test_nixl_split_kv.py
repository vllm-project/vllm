# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pulling KV from prefill peers that register K and V as separate regions."""

from collections import defaultdict
from unittest.mock import MagicMock

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlConnectorWorker
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
    RemoteMeta,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.split_kv import (
    SplitKVReceiver,
    StagingAllocator,
    interleave_kv,
    split_kv_region_pairs,
)

HEADS, TOKENS, HEAD_DIM = 2, 4, 8
DTYPE = torch.bfloat16
HALF = HEADS * TOKENS * HEAD_DIM * DTYPE.itemsize  # bytes of one K or V block


def test_staging_allocator_reuses_and_merges():
    alloc = StagingAllocator(10)
    a, b = alloc.alloc(4), alloc.alloc(4)
    assert a == (0, 4) and b == (4, 8)
    assert alloc.alloc(3) is None
    alloc.release(a)
    alloc.release(b)
    assert alloc.alloc(10) == (0, 10)


def test_interleave_kv_matches_packed_layout():
    packed = torch.randn(6, HEADS, TOKENS, 2 * HEAD_DIM).to(DTYPE)
    ids = torch.tensor([4, 1])
    k, v = packed[ids, ..., :HEAD_DIM].clone(), packed[ids, ..., HEAD_DIM:].clone()
    cache = torch.zeros_like(packed)
    interleave_kv(cache, k, v, ids)
    assert torch.equal(cache[ids], packed[ids])
    untouched = [i for i in range(6) if i not in ids.tolist()]
    assert not cache[untouched].any()


def _meta(num_regions, region_members=None, block_len=HALF):
    return NixlAgentMetadata(
        engine_id="prefill-0",
        agent_metadata=b"",
        kv_caches_base_addr=[0x10000 * (r + 1) for r in range(num_regions)],
        device_id=3,
        num_blocks=16,
        block_lens=[block_len] * num_regions,
        block_strides=[block_len] * num_regions,
        kv_cache_layout="HND",
        block_size=TOKENS,
        attn_backend_name="neuron",
        physical_blocks_per_group=[1],
        region_members=region_members or [],
    )


LOCAL = {"layers.0.attn": [0], "layers.1.attn": [1]}


def test_region_pairs_by_layer_name():
    members = [
        ["layers.1.attn"],
        ["layers.0.attn"],
        ["layers.1.attn"],
        ["layers.0.attn"],
    ]
    assert split_kv_region_pairs(_meta(4, members), LOCAL) == [(1, 3), (0, 2)]


def test_region_pairs_positional_without_layer_names():
    assert split_kv_region_pairs(_meta(4), LOCAL) == [(0, 1), (2, 3)]


@pytest.mark.parametrize("num_regions", [2, 3, 6])
def test_region_pairs_reject_other_layouts(num_regions):
    assert split_kv_region_pairs(_meta(num_regions), LOCAL) is None


class _FakeNixl:
    def __init__(self):
        self.dlists = {}
        self.reads = []
        self.released = []

    def get_reg_descs(self, descs, mem_type):
        return descs

    def register_memory(self, descs):
        pass

    def prep_xfer_dlist(self, agent, descs, mem_type):
        handle = len(self.dlists) + 100
        self.dlists[handle] = (agent, [tuple(int(x) for x in d) for d in descs])
        return handle

    def release_dlist_handle(self, handle):
        self.released.append(handle)

    def make_prepped_xfer(self, op, local, local_ids, remote, remote_ids, notif_msg):
        self.reads.append(
            (op, local, list(local_ids), remote, list(remote_ids), notif_msg)
        )
        return len(self.reads)

    def transfer(self, handle):
        pass


def _receiver(num_blocks=8, slots=6):
    caches = [  # two layers
        torch.zeros(num_blocks, HEADS, TOKENS, 2 * HEAD_DIM, dtype=DTYPE)
        for _ in range(2)
    ]
    nixl = _FakeNixl()
    rx = SplitKVReceiver(nixl, "VRAM", caches, 2 * HALF, slots)
    rx.add_peer(_meta(4), 0, "agent-p", [(0, 1), (2, 3)])
    return rx, nixl, caches


def test_read_uses_prepared_descriptor_lists():
    rx, nixl, _ = _receiver()
    rx.read("prefill-0", 0, "req", [5, 6, 2], [10, 11, 3], b"r:1")
    op, local, local_ids, remote, remote_ids, notif = nixl.reads[0]
    assert (op, notif) == ("READ", b"r:1")
    local_agent, local_descs = nixl.dlists[local]
    remote_agent, remote_descs = nixl.dlists[remote]
    assert (local_agent, remote_agent) == ("NIXL_INIT_AGENT", "agent-p")
    # Rows (layer, K/V): 2 layers x 2, of 6 staging slots / 16 peer blocks each.
    assert len(local_descs) == 4 * 6 and len(remote_descs) == 4 * 16
    assert local_ids == [r * 6 + s for r in range(4) for s in (0, 1, 2)]
    assert remote_ids == [r * 16 + b for r in range(4) for b in (10, 11, 3)]
    base = _meta(4).kv_caches_base_addr
    assert remote_descs[10] == (base[0] + 10 * HALF, HALF, 3)  # K of layer 0
    assert remote_descs[16 + 10] == (base[1] + 10 * HALF, HALF, 3)  # V of layer 0
    assert remote_descs[3 * 16 + 3] == (base[3] + 3 * HALF, HALF, 3)  # V of layer 1
    staging = rx._staging.data_ptr()
    assert local_descs[6 + 1] == (staging + 7 * HALF, HALF, 0)  # slot 1, V of layer 0


def test_add_peer_again_releases_the_old_list():
    rx, nixl, _ = _receiver()
    (old,) = [h for h, (agent, _) in nixl.dlists.items() if agent == "agent-p"]
    rx.add_peer(_meta(4), 0, "agent-p", [(0, 1), (2, 3)])
    rx.drop_peer("prefill-0")
    assert old in nixl.released and len(nixl.released) == 2


def test_finish_interleaves_staged_kv_and_frees_staging():
    rx, _, caches = _receiver()
    local_ids = [5, 2]
    rx.read("prefill-0", 0, "req", local_ids, [0, 1], b"r:1")
    expected = torch.randn(len(caches), 2, HEADS, TOKENS, 2 * HEAD_DIM).to(DTYPE)
    for layer in range(len(caches)):
        k = expected[layer, :, ..., :HEAD_DIM].contiguous()
        v = expected[layer, :, ..., HEAD_DIM:].contiguous()
        rx._staging[layer, 0, :2] = k.view(torch.uint8).view(2, HALF)
        rx._staging[layer, 1, :2] = v.view(torch.uint8).view(2, HALF)
    assert rx.finish("req")
    rx.release_finished()
    for layer, cache in enumerate(caches):
        assert torch.equal(cache[local_ids], expected[layer])
    assert rx._allocator.alloc(6) == (0, 6)
    assert not rx.finish("req")


def test_full_staging_returns_none_and_discard_frees():
    rx, _, _ = _receiver(slots=3)
    assert rx.read("prefill-0", 0, "a", [0, 1], [0, 1], b"a:1") is not None
    assert rx.read("prefill-0", 0, "b", [2, 3], [2, 3], b"b:1") is None
    rx.discard("a")
    assert rx.read("prefill-0", 0, "b", [2, 3], [2, 3], b"b:1") is not None


def test_add_peer_rejects_block_size_mismatch():
    rx, _, _ = _receiver()
    with pytest.raises(NotImplementedError, match="KV heads per rank"):
        rx.add_peer(_meta(4, block_len=HALF * 2), 0, "agent-q", [(0, 1), (2, 3)])


def _split_kv_worker():
    worker = object.__new__(NixlConnectorWorker)
    worker._split_kv = MagicMock()
    worker.transfer_topo = MagicMock()
    worker.transfer_topo.dcp_consumer_count.return_value = 1
    worker.tp_rank = 0
    worker._has_mamba = False
    worker._remote_agents = {"prefill-0": {(0, 0): "agent-p"}}
    worker._recving_transfers = defaultdict(list)
    worker.nixl_wrapper = MagicMock()
    return worker


def _recv_meta(local_block_ids):
    remote = RemoteMeta([[10, 11, 3]], "host", 1234, "prefill-0", "req-p")
    return ReqMeta(local_block_ids, local_block_ids, tp_size=1, remote=remote)


@pytest.mark.parametrize("local_block_ids", [[], ()])
def test_nothing_to_read_only_notifies_prefill(local_block_ids):
    """A request aborted before it was scheduled ([]) or a full local hit (())
    must free P's blocks without reading."""
    worker = _split_kv_worker()
    worker._read_split_kv_blocks("req", _recv_meta(local_block_ids))
    worker.nixl_wrapper.send_notif.assert_called_once_with(
        "agent-p", notif_msg=b"req-p:1"
    )
    worker._split_kv.read.assert_not_called()
    assert "req" not in worker._recving_transfers


def test_partial_prefix_hit_reads_only_the_uncached_suffix():
    worker = _split_kv_worker()
    worker._split_kv.read.return_value = 7
    worker._read_split_kv_blocks("req", _recv_meta([[5, 6]]))
    worker._split_kv.read.assert_called_once_with(
        "prefill-0", 0, "req", [5, 6], [11, 3], b"req-p:1"
    )
    assert worker._recving_transfers["req"] == [7]
    worker.nixl_wrapper.send_notif.assert_not_called()


@pytest.mark.parametrize("outcome", [None, RuntimeError("setup failed")])
def test_read_that_cannot_start_fails_the_request(outcome):
    """Full staging (None) or a setup error fails the request and frees its
    staging instead of leaving it waiting."""
    worker = _split_kv_worker()
    worker._log_failure = MagicMock()
    worker._handle_failed_transfer = MagicMock()
    worker._recv_failures = set()
    if isinstance(outcome, Exception):
        worker._split_kv.read.side_effect = outcome
    else:
        worker._split_kv.read.return_value = outcome
    worker._read_split_kv_blocks("req", _recv_meta([[5, 6, 2]]))
    failed = worker._handle_failed_transfer.call_args
    assert failed.args == ("req", None, worker._recv_failures)
    if isinstance(outcome, Exception):
        assert failed.kwargs == {"error": outcome}
        worker._split_kv.discard.assert_called_once_with("req")
    assert "req" not in worker._recving_transfers
