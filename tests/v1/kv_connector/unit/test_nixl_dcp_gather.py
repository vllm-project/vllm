# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL DCP gather: a token-interleaved DCP decode rank copies its tokens out
of whole pages read from a non-DCP prefill."""

from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import dcp_gather
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.dcp_gather import (
    SCATTER_REGION_COLS,
    DcpGather,
    DcpGatherConfig,
    GatherJob,
    PageLayout,
    StagingSlots,
    layout_words,
    scatter_rank_tokens,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import ReadSpec
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec


def _config(**extra) -> KVTransferConfig:
    return KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config=extra,
    )


@pytest.mark.cpu_test
def test_gather_config_defaults_to_off_and_owner_mode():
    assert not DcpGatherConfig.from_kv_transfer_config(None).enabled
    config = DcpGatherConfig.from_kv_transfer_config(_config(dcp_gather=True))
    assert config == DcpGatherConfig(enabled=True)
    side = DcpGatherConfig.from_kv_transfer_config(
        _config(dcp_gather=True, dcp_gather_scatter_stream="side")
    )
    assert not side.scatter_on_model_stream and side.num_ctas == 132


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "extra",
    [
        {"dcp_gather": "1"},
        {"dcp_gather_owner": 1},
        {"dcp_gather_slots": 0},
        {"dcp_gather_ctas": 2.5},
        {"dcp_gather_scatter_stream": "default"},
        {"dcp_gather_peer_timeout_s": "300"},
    ],
)
def test_gather_config_rejects_invalid_values(extra):
    with pytest.raises(ValueError):
        DcpGatherConfig.from_kv_transfer_config(_config(**extra))


def _rank_page(
    remote_page: torch.Tensor, layout: PageLayout, dcp_size: int, dcp_rank: int
) -> torch.Tensor:
    """Reference, token by token: local token `l` is remote token
    `l * dcp_size + dcp_rank`. A tiled page holds sub-array 0 of a tile's
    tokens, then sub-array 1."""
    tile = layout.tile_tokens or 1
    bytes_per_token = layout.bytes_per_token
    local_tokens = remote_page.numel() // bytes_per_token // dcp_size
    local_page = torch.empty(local_tokens * bytes_per_token, dtype=torch.uint8)

    def ranges(token: int):
        start = token // tile * tile * bytes_per_token
        for sub in layout.sub_bytes:
            begin = start + token % tile * sub
            yield begin, begin + sub
            start += tile * sub

    for local in range(local_tokens):
        remote = local * dcp_size + dcp_rank
        for (src, src_end), (dst, dst_end) in zip(ranges(remote), ranges(local)):
            local_page[dst:dst_end] = remote_page[src:src_end]
    return local_page


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Triton kernel")
@pytest.mark.parametrize("dcp_size", [2, 8])
def test_scatter_copies_each_ranks_tokens_into_its_blocks(dcp_size):
    """One launch scatters two regions with different page layouts (an MLA
    page and a tiled indexer key page) from shuffled staging slots into
    strided KV blocks, skipping positions without a local block."""
    device = torch.device(current_platform.device_type, 0)
    local_tokens = 128
    layouts = [PageLayout((64,)), PageLayout((128, 4), tile_tokens=64)]
    slots = [2, 0, 3]
    local_blocks = [[5, -1, 1], [0, 4, -1]]
    num_slots, num_blocks = 4, 6
    generator = torch.Generator().manual_seed(0)
    for dcp_rank in (0, dcp_size - 1):
        stagings, caches, rows = [], [], []
        for layout in layouts:
            page_len = local_tokens * layout.bytes_per_token
            staging = torch.randint(
                0, 256, (num_slots, page_len * dcp_size), generator=generator
            ).to(torch.uint8)
            # Padded blocks: the block stride exceeds the page.
            cache = torch.full((num_blocks, page_len + 64), 7, dtype=torch.uint8)
            stagings.append(staging.to(device))
            caches.append(cache.to(device))
            rows.append(
                [
                    stagings[-1].data_ptr(),
                    staging.stride(0),
                    caches[-1].data_ptr(),
                    cache.stride(0),
                    *layout_words(layout),
                    dcp_rank,
                ]
            )
        regions = torch.tensor(rows, dtype=torch.int64, device=device)
        assert regions.shape[1] == SCATTER_REGION_COLS
        index = torch.tensor(
            slots + [b for blocks in local_blocks for b in blocks],
            dtype=torch.int32,
            device=device,
        )
        scatter_rank_tokens(regions, index, len(slots), local_tokens, dcp_size, 8)

        for layout, staging, cache, blocks in zip(
            layouts, stagings, caches, local_blocks
        ):
            page_len = local_tokens * layout.bytes_per_token
            expected = torch.full(cache.shape, 7, dtype=torch.uint8)
            for slot, block in zip(slots, blocks):
                if block >= 0:
                    expected[block, :page_len] = _rank_page(
                        staging[slot].cpu(), layout, dcp_size, dcp_rank
                    )
            torch.testing.assert_close(cache.cpu(), expected, rtol=0, atol=0)


class _FakeWorker:
    """The worker state the owner-mode steps read and write."""

    _TRANSFER_MODE = "pull"

    def __init__(self):
        self.dcp_rank, self.dcp_size = 0, 2
        self.engine_id, self.tp_rank, self.device_id = "decode", 0, 0
        self.kv_caches_base_addr = {"decode": [[0]]}
        self.block_stride_per_layer = self.block_len_per_layer = [1]
        self.region_num_blocks = [1]
        self.block_size, self.pcp_size, self.use_host_buffer = 64, 1, False
        self._physical_blocks_per_logical_kv_block = 1
        self._head_sharded_draft_regions = self._dcp_replicated_groups = ()
        self.vllm_config = MagicMock()
        self.vllm_config.parallel_config.cp_kv_cache_interleave_size = 1
        self.nixl_wrapper = MagicMock()
        self._recving_metadata: dict[str, object] = {}
        self._recving_transfers: dict[str, list[int]] = {}
        self._recv_failures: set[str] = set()
        # (request, counted against the prefill engine)
        self.failed: list[tuple[str, bool]] = []

    def _handle_failed_transfer(
        self, req_id, handle, failed_req_ids=None, record_failed_transfer=True
    ):
        self.failed.append((req_id, record_failed_transfer))
        if failed_req_ids is not None:
            failed_req_ids.add(req_id)
        return True

    def _log_failure(self, **kwargs):
        pass


def _owner_job() -> tuple[DcpGather, _FakeWorker, GatherJob]:
    """Rank 0 of a DCP-2 group with a request whose two pages rank 1 owns."""
    worker = _FakeWorker()
    gather = DcpGather(worker, DcpGatherConfig(enabled=True))  # type: ignore[arg-type]
    gather._gather_slots = StagingSlots(4)
    gather._gather_pack_slots = StagingSlots(4)
    gather._gather_peers = {1: {"name": "peer1"}}
    gather._peer_agents = frozenset({"peer1"})
    job = GatherJob(
        req_id="req",
        engine_id="prefill",
        remote_rank=0,
        items=[[(3, 10), (4, 11)]],
        owned=[],
        peer_needed=frozenset({0, 1}),
    )
    gather.jobs["req"] = job
    worker._recving_metadata["req"] = object()
    return gather, worker, job


def _advance(gather: DcpGather) -> set[str]:
    """One step in which the request's own reads are done."""
    done = {"req"}
    gather.advance(done, set())
    return done


@pytest.mark.cpu_test
def test_owner_reports_once_every_page_landed_from_its_owner():
    gather, worker, _ = _owner_job()
    assert _advance(gather) == set()
    # Only the DCP group's agents speak the gather protocol.
    assert not gather.on_peer_notif("prefill", "DG:0,1:req")
    assert gather.on_peer_notif("peer1", "DG:0:req")
    assert _advance(gather) == set()
    assert gather.on_peer_notif("peer1", "DG:1:req")
    assert _advance(gather) == {"req"}
    assert not gather.jobs and not worker._recv_failures


@pytest.mark.cpu_test
def test_owner_timeout_counts_from_the_last_landed_page():
    gather, worker, job = _owner_job()
    gather.on_peer_notif("peer1", "DG:0:req")
    job.peer_progress_at -= 400  # page 0 landed since: not stalled
    _advance(gather)
    assert not worker._recv_failures
    job.peer_progress_at -= 400  # nothing landed since
    _advance(gather)
    assert worker._recv_failures == {"req"}
    worker.nixl_wrapper.send_notif.assert_called_once_with(
        "peer1", notif_msg=b"DGF::req"
    )


@pytest.mark.cpu_test
def test_owner_reads_notifs_only_from_its_dcp_peers(monkeypatch):
    """NIXL names a loaded agent with bytes but keys notifications by str."""
    worker = _FakeWorker()
    worker.nixl_wrapper.add_remote_agent.return_value = b"peer1"
    gather = DcpGather(worker, DcpGatherConfig(enabled=True))  # type: ignore[arg-type]

    def all_gather_object(out, info, group):
        out[:] = [info, dict(info, rank=1)]

    monkeypatch.setattr(dcp_gather, "get_dcp_group", lambda: MagicMock(world_size=2))
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    gather.exchange_peers()
    assert gather.on_peer_notif("peer1", "DGF::req")
    assert not gather.on_peer_notif("prefill", "DGF::other")
    assert set(gather._gather_peer_failed) == {"req"}


@pytest.mark.cpu_test
def test_owner_peer_failure_fails_the_request():
    gather, worker, _ = _owner_job()
    assert gather.on_peer_notif("peer1", "DGF::req")
    _advance(gather)
    assert worker._recv_failures == {"req"}
    assert not gather.jobs


@pytest.mark.cpu_test
def test_failed_write_to_a_peer_spares_the_prefill_and_holds_the_request():
    """A failed request is held while its writes into the peers' KV blocks
    are in flight; a failed write fails the request, not the prefill."""
    gather, worker, job = _owner_job()
    worker._recv_failures.add("req")
    job.pushing = 1
    gather._gather_push_rounds.append(["req", [7], [0]])
    worker.nixl_wrapper.check_xfer_state.return_value = "PROC"
    assert _advance(gather) == set()
    assert "req" in gather.jobs and "req" in worker._recving_transfers

    worker._recving_transfers.clear()
    worker.nixl_wrapper.check_xfer_state.return_value = "ERR"
    assert _advance(gather) == {"req"}
    assert worker.failed == [("req", False)]
    assert not gather.jobs and not gather._gather_push_rounds


def _read_mode_gather(num_slots: int, worker: _FakeWorker | None = None):
    """Without owner mode: every rank reads every page itself."""
    worker = worker or _FakeWorker()
    config = DcpGatherConfig(enabled=True, owner=False, num_slots=num_slots)
    gather = DcpGather(worker, config)  # type: ignore[arg-type]
    gather._gather_slots = StagingSlots(num_slots)
    gather._gather_local_handle = 1
    gather._gather_dst_handles["prefill"] = 2
    gather._gather_remote_offsets["prefill"] = np.array([100])
    return gather, worker


def _remote_pages_read(worker: _FakeWorker) -> list[list[int]]:
    """Remote descriptors (region offset + block) of each READ posted."""
    calls = worker.nixl_wrapper.make_prepped_xfer.call_args_list
    return [call.args[4].tolist() for call in calls]


@pytest.mark.cpu_test
def test_without_owner_mode_reads_wait_for_free_staging_slots():
    """A round reads as many pages as staging slots are free. A request that
    found none is held and polled again; a failed one keeps its slots until
    its read is gone."""
    gather, worker = _read_mode_gather(num_slots=1)
    for req_id, items in (("a", [(3, 10), (4, 11)]), ("b", [(5, 12)])):
        job = GatherJob(req_id, "prefill", remote_rank=0, items=[items])
        gather.jobs[req_id] = job
        worker._recving_metadata[req_id] = object()
        worker._recving_transfers.setdefault(req_id, [])
        gather.post_round(job)
    assert _remote_pages_read(worker) == [[110]]

    done = {"b"}
    gather.advance(done, set())
    assert done == set() and worker._recving_transfers["b"] == []

    gather.advance(set(), {"a"})
    assert "a" in gather.jobs and _remote_pages_read(worker) == [[110]]

    del worker._recving_transfers["a"]
    gather.advance({"b"}, {"a"})
    assert "a" not in gather.jobs
    assert _remote_pages_read(worker) == [[110], [112]]


class _FakePullWorker(_FakeWorker):
    """The pull worker state a gathered request's reads go through."""

    def __init__(self, group_spec_types: list[type]):
        super().__init__()
        self._dcp_gather: DcpGather | None = None
        self._group_spec_types = group_spec_types
        self.kv_cache_config = MagicMock()
        self._remote_agents = {"prefill": {(0, 0): "prefill-agent"}}
        self.src_xfer_handles_by_block_size = {self.block_size: 1}
        self._pending_recv_notifs: dict[str, list] = {}
        self.state_reads: list[tuple[ReadSpec, bool]] = []

    def _single_remote_stage(self, engine_id):
        return MagicMock(pp_rank=0)

    def _read_blocks(self, read_spec, defer_notif=False, **kwargs):
        self.state_reads.append((read_spec, defer_notif))
        return True


@pytest.mark.cpu_test
def test_gather_pairs_skip_cached_and_null_blocks_and_read_state_regularly():
    """Local block i of an attention group pairs with remote block
    `locally cached blocks + i`, the null block (sliding window) is skipped,
    and a state group keeps the regular read, notifying after the gather."""
    worker = _FakePullWorker([AttentionSpec, MambaSpec])
    gather, _ = _read_mode_gather(4, worker)
    gather.regions["prefill"] = [MagicMock(local_region=0)]
    gather.local_region_groups = {0: [0]}
    worker._dcp_gather = gather
    meta = MagicMock(local_block_ids=([5, 0, 7], [9]), local_num_computed_blocks=[1, 0])
    meta.remote.engine_id = "prefill"
    meta.remote.block_ids = ([20, 21, 22, 23], [30])
    plan = MagicMock(all_source_ranks=[0], local_consumers=1)

    NixlPullConnectorWorker._read_blocks_for_req_gather(
        worker,  # type: ignore[arg-type]
        "req",
        meta,
        plan,
    )
    assert gather.jobs["req"].items == [[(5, 21), (7, 23)]]
    assert _remote_pages_read(worker) == [[121, 123]]
    [(state_read, defer_notif)] = worker.state_reads
    assert state_read.local_block_ids == [[], [9]]
    assert state_read.remote_block_ids == [[], [30]]
    assert defer_notif


def _pairing(remote_tp=1, remote_pp=1, prefill_block=128, interleave=1):
    """Pair a DCP-2 decode of block size 64 with a prefill."""
    worker = _FakeWorker()
    worker.vllm_config.parallel_config.cp_kv_cache_interleave_size = interleave
    gather = DcpGather(worker, DcpGatherConfig(enabled=True))  # type: ignore[arg-type]
    meta = MagicMock(
        engine_id="prefill",
        block_size=prefill_block,
        physical_blocks_per_logical_kv_block=1,
    )
    return gather.pairs_with(meta, remote_tp, 1, remote_pp)


@pytest.mark.cpu_test
def test_pairs_with_a_tp1_prefill_of_dcp_blocks():
    assert _pairing()
    assert not _pairing(remote_tp=2)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "kwargs, reason",
    [
        ({"remote_pp": 2}, "prefill PP size 2"),
        ({"prefill_block": 64}, "prefill block size 64 != local 64 x DCP 2"),
        ({"interleave": 64}, "cp_kv_cache_interleave_size != 1"),
    ],
)
def test_pairs_with_rejects_an_unsupported_prefill(kwargs, reason):
    with pytest.raises(NotImplementedError, match=reason):
        _pairing(**kwargs)


@pytest.mark.cpu_test
@pytest.mark.parametrize("enabled, reserved", [(True, 1), (None, 0)])
def test_registration_reserves_buffers_only_when_set(monkeypatch, enabled, reserved):
    """With `dcp_gather` set the buffers are reserved at KV registration; unset,
    a decoder that never pairs through the gather path holds none."""
    calls: list[str] = []
    monkeypatch.setattr(DcpGather, "_reserve_buffers", lambda self: calls.append("r"))
    monkeypatch.setattr(DcpGather, "exchange_peers", lambda self: calls.append("x"))
    config = DcpGatherConfig(enabled=enabled)
    gather = DcpGather(_FakeWorker(), config)  # type: ignore[arg-type]
    gather.setup_local()
    assert calls.count("r") == reserved and calls[-1] == "x"


# A long prompt with a sliding-window group: 3 x 11264 + 2000 tokens, a DCP-8
# decode of block size 1408 (prefill block 11264) and a 2048-token window. The
# window covers request blocks 23-25 of the decode, i.e. sub-blocks 7, 0 and 1
# of prefill blocks 2 and 3.
_LONG = 3 * 11264 + 2000
_LONG_ITEMS = [(80, 7, 7), (81, 0, 9), (82, 1, 9)]


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "num_tokens, local, remote, start, expected",
    [
        # One prefill block: front and tail pairing agree.
        (100, [5], [20], 0, [(5, 0, 20)]),
        # A local prefix hit drops the cached head of the local list.
        (5000, [11, 12, 13], [20], 1, [(11, 1, 20), (12, 2, 20), (13, 3, 20)]),
        # Whole lists, out-of-window blocks null.
        (_LONG, [0] * 23 + [80, 81, 82], [0, 0, 7, 9], 0, _LONG_ITEMS),
        # In-window tails only (`get_exchange_clipped_blocks`): the lists no
        # longer start at the first token.
        (_LONG, [80, 81, 82], [0, 7, 9], 0, _LONG_ITEMS),
        (_LONG, [80, 81, 82], [7, 9], 0, _LONG_ITEMS),
        # A local block with no prefill block is left out, not read from
        # another block.
        (_LONG, [80, 81, 82], [9], 0, _LONG_ITEMS[1:]),
        # Without the token count, the lists are paired from the front.
        (None, [0] * 23 + [80, 81, 82], [0, 0, 7, 9], 0, _LONG_ITEMS),
    ],
)
def test_direct_blocks_pair_from_the_last_token(
    num_tokens, local, remote, start, expected
):
    """A non-DCP group (e.g. a sliding-window draft) pairs local block i with
    sub-block i % DCP of prefill block i // DCP, counted from the request's
    last token: never the null block 0, whose bytes are another group's."""
    worker = MagicMock(dcp_size=8)
    worker.kv_cache_config.transfer_groups = [MagicMock(block_size=1408)]
    items = NixlPullConnectorWorker._gather_direct_items(
        worker,  # type: ignore[arg-type]
        0,
        local,
        remote,
        start,
        num_tokens,
    )
    assert items == expected


class _ByteNixl:
    """NIXL over one byte array: descriptors are (offset, length) ranges."""

    def __init__(self, mem: np.ndarray):
        self.mem = mem
        self.lists: dict[int, list[tuple[int, int]]] = {}

    def get_reg_descs(self, *args, **kwargs):
        return object()

    def register_memory(self, *args, **kwargs):
        pass

    def prep_xfer_dlist(self, agent, rows, mem_type=None):
        handle = len(self.lists)
        self.lists[handle] = [
            (int(addr) + i * int(stride), int(length))
            for addr, length, _, stride, num_blocks in rows
            for i in range(int(num_blocks))
        ]
        return handle

    def make_prepped_xfer(self, op, local_handle, local_ids, remote_handle, ids):
        assert op == "READ" and len(local_ids) == len(ids)
        for local_id, remote_id in zip(local_ids, ids):
            (dst, n), (src, m) = (
                self.lists[local_handle][local_id],
                self.lists[remote_handle][remote_id],
            )
            assert n == m
            self.mem[dst : dst + n] = self.mem[src : src + m]
        return object()

    def transfer(self, handle):
        pass


@pytest.mark.cpu_test
@pytest.mark.parametrize("total_heads", [8, 16])
def test_direct_read_copies_each_of_the_ranks_heads(monkeypatch, total_heads):
    """A TP8 x DCP8 decode rank holds `total_heads / 8` KV heads of a direct
    region: its pages are [heads, tokens, content], the TP1 prefill's
    [total_heads, 8 x tokens, content]. Every local (head, token) gets the
    prefill's (rank's head, token) of its sub-block, also with 2 heads per
    rank, whose ranges in the prefill page are not adjacent."""
    tp, dcp, rank, tokens, content, remote_blocks = 8, 8, 3, 4, 5, 3
    heads = total_heads // tp
    remote_len = total_heads * dcp * tokens * content
    local_len = heads * tokens * content
    local_blocks = remote_blocks * dcp
    local_base = remote_len * remote_blocks
    mem = np.zeros(local_base + local_len * local_blocks, dtype=np.uint8)
    # Prefill cell (block, head, token) = [block, head, token, 0xA5, 0xA5].
    prefill = mem[:local_base].reshape(remote_blocks, total_heads, dcp * tokens, 5)
    prefill[...] = 0xA5
    prefill[..., 0] = np.arange(remote_blocks)[:, None, None]
    prefill[..., 1] = np.arange(total_heads)[None, :, None]
    prefill[..., 2] = np.arange(dcp * tokens)[None, None, :]

    layer = "draft.layers.0.attn"
    spec = MagicMock(num_kv_heads=heads)
    worker = MagicMock(
        tp_rank=rank,
        dcp_size=dcp,
        device_id=0,
        engine_id="decode",
        kv_cache_layout="BLHNC",
        num_regions=1,
        region_names=[layer],
        region_members=[[layer]],
        _layer_specs={layer: spec},
        block_len_per_layer=[local_len],
        block_stride_per_layer=[local_len],
        region_num_blocks=[local_blocks],
        kv_caches_base_addr={"decode": {rank: [local_base]}},
        _group_region_indices=[[0]],
        _ssm_region_indices=set(),
        _ple_region_index=None,
        nixl_wrapper=_ByteNixl(mem),
        _registered_descs=[],
        _recving_transfers={"req": []},
        _TRANSFER_MODE="pull",
    )
    worker.kv_cache_config.transfer_groups = [MagicMock(dcp_sharded=False)]
    worker.transfer_topo.tp_ratio.return_value = tp

    def reserve(self):
        self._reserved_staging = torch.empty(0, dtype=torch.uint8)

    monkeypatch.setattr(DcpGather, "_reserve_buffers", reserve)
    gather = DcpGather(worker, DcpGatherConfig(enabled=True, owner=False))
    geometry = dcp_gather.GatherRemoteGeometry(
        base_addrs=[0],
        block_lens=[remote_len],
        block_strides=[remote_len],
        region_num_blocks=[remote_blocks],
        device_id=0,
        kv_cache_layout="BLHNC",
    )
    pairs = MagicMock(partner=[0], remote_ssm_regions=None, remote_ple_region=None)
    gather.setup_remote("prefill", "prefill-agent", geometry, pairs, "VRAM")
    # Sub-block k of prefill block j lands in local block j * DCP + k.
    items = [(j * dcp + k, k, j) for j in range(remote_blocks) for k in range(dcp)]
    assert gather.post_direct("req", "prefill", 0, [items])

    local = mem[local_base:].reshape(local_blocks, heads, tokens, 5)
    expected = np.full_like(local, 0xA5)
    for j in range(remote_blocks):
        for k in range(dcp):
            expected[j * dcp + k, ..., 0] = j
            expected[j * dcp + k, ..., 1] = (rank * heads + np.arange(heads))[:, None]
            expected[j * dcp + k, ..., 2] = k * tokens + np.arange(tokens)
    np.testing.assert_array_equal(local, expected)
