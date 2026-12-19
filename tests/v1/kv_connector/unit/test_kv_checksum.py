# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side KV checksums match their definition (per-slice checksums
weighted by layer and head), computed independently here, whatever the TP,
PP or context sharding, replication, memory layout or kernel block size of
the KV cache."""

import copy
from collections.abc import Iterable
from dataclasses import replace
from itertools import product
from typing import Any

import msgspec
import numpy as np
import pytest
import torch

from vllm.config import CacheConfig, KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_checksum import checksum
from vllm.distributed.kv_transfer.kv_checksum.checksum import (
    MAX_KV_HEADS_PER_LAYER,
    KVChecksumBlocks,
    KVChecksumRecord,
    KVChecksumScheduled,
    kv_checksum_platform_supported,
)
from vllm.distributed.kv_transfer.kv_checksum.kernels import DCPLayout
from vllm.distributed.kv_transfer.kv_checksum.scheduler import (
    KVChecksumPayload,
    _sum_replicas,
)
from vllm.distributed.kv_transfer.kv_checksum.worker import (
    KVChecksumWorker,
    PendingKVChecksums,
    _group_fingerprint,
    _mamba_components,
    _UnsupportedGroupError,
)
from vllm.distributed.kv_transfer.kv_connector.utils import (
    KVOutputAggregator,
    sliding_window_transfer_blocks,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.platforms import current_platform
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    ComponentSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheSpec,
    MambaSpec,
    ManagerConfig,
    MLAAttentionSpec,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

from .utils import MAMBA_LAYERS, mamba_rank_pages

# KV checksums are computed by a Triton kernel, on CUDA, ROCm or XPU.
_NEEDS_TRITON = pytest.mark.skipif(
    not kv_checksum_platform_supported(), reason="needs a GPU with Triton"
)

# KV caches live here; logical KV and the reference checksums stay on the host.
DEVICE = current_platform.device_type

BLOCK_SIZE = 16
HEAD_SIZE = 8  # (K + V) * bf16 = 32 bytes = 4 pieces per cell
CELL_BYTES = 4 * HEAD_SIZE
NUM_BLOCKS = 6
# Three blocks covering 40 tokens: the last block (id 4) holds tokens 32..39.
BLOCKS = KVChecksumBlocks(num_tokens=40, groups={0: (0, [3, 1, 4])})


def _name(layer: int) -> str:
    return f"model.layers.{layer}.self_attn.attn"


def _spec(
    heads: int, block_size: int = BLOCK_SIZE, head_size: int = HEAD_SIZE, **kwargs
) -> AttentionSpec:
    return AttentionSpec(
        block_size=block_size,
        num_kv_heads=heads,
        head_size=head_size,
        dtype=torch.bfloat16,
        **kwargs,
    )


def _config(*groups: KVCacheGroup) -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=NUM_BLOCKS, kv_cache_tensors=[], kv_cache_groups=list(groups)
    )


def _group(
    spec: KVCacheSpec,
    *layer_names: str,
    manager_config: ManagerConfig | None = None,
    **kwargs,
) -> KVCacheGroup:
    if manager_config is None:
        manager_config = (
            MambaManager.config()
            if isinstance(spec, MambaSpec)
            else FullAttentionManager.config()
        )
    names = layer_names or (_name(0),)
    return KVCacheGroup.from_layers(
        {name: KVCacheLayerConfig(manager_config, spec) for name in names},
        **kwargs,
    )


def _worker(
    config,
    caches,
    *,
    tp_rank=0,
    tp_size=1,
    uniform_kv_heads=2,
    draft_layers=(),
    **kwargs,
):
    return KVChecksumWorker(
        config,
        caches,
        tp_rank=tp_rank,
        tp_size=tp_size,
        pp_rank=0,
        uniform_kv_heads=uniform_kv_heads,
        draft_layer_names=frozenset(draft_layers),
        **kwargs,
    )


def _logical_kv(
    heads: int, seed: int = 0, tokens: int = BLOCK_SIZE, cell_bytes: int = CELL_BYTES
) -> torch.Tensor:
    """Random logical KV bytes of one layer: [blocks, heads, tokens, cell]."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(
        0,
        256,
        (NUM_BLOCKS, heads, tokens, cell_bytes),
        generator=gen,
        dtype=torch.uint8,
    )


def _cache(logical: torch.Tensor, *, token_major=False, kernel_split=1):
    """A bf16 [B, H, N, C] cache view holding `logical`, in a given layout."""
    blocks, heads, tokens, cell = logical.shape
    data = logical.view(blocks, heads, kernel_split, tokens // kernel_split, cell)
    data = data.permute(0, 2, 1, 3, 4).reshape(
        blocks * kernel_split, heads, tokens // kernel_split, cell
    )
    if token_major:
        storage = torch.empty(
            blocks * kernel_split,
            tokens // kernel_split,
            heads,
            cell,
            dtype=torch.uint8,
            device=DEVICE,
        )
        view = storage.permute(0, 2, 1, 3)
    else:
        view = torch.empty_like(data, device=DEVICE)
    view.copy_(data)
    return view.view(torch.bfloat16)


def _reference(
    layers: dict[int, torch.Tensor], blocks: KVChecksumBlocks = BLOCKS
) -> np.ndarray:
    """Checksums from the definition: each (layer, head) slice of a block is
    s = sum_j x_j * (2j + 1) over its 8-byte pieces, numbered in token order
    from the request's first token, and the block's checksum is sum m * s with
    m = 2 * (layer * H + head) + 1.

    `layers` maps layer numbers to the KV of all their heads.
    """
    start, block_ids = blocks.groups[0]
    sums = np.zeros(len(block_ids), dtype=np.uint64)
    for number, kv in layers.items():
        pieces = kv.contiguous().view(torch.int64).numpy().view(np.uint64)
        _, heads, tokens, num_pieces = pieces.shape
        head = np.arange(heads, dtype=np.uint64)[:, None, None]
        token = np.arange(tokens, dtype=np.uint64)[None, :, None]
        piece = np.arange(num_pieces, dtype=np.uint64)[None, None, :]
        slice_factor = np.uint64(2) * (
            np.uint64(number * MAX_KV_HEADS_PER_LAYER) + head
        ) + np.uint64(1)
        for row, block_id in enumerate(block_ids):
            first_token = np.uint64((start + row) * tokens)
            position = (first_token + token) * np.uint64(num_pieces) + piece
            weights = slice_factor * (np.uint64(2) * position + np.uint64(1))
            block = pieces[block_id].copy()
            block[:, max(0, blocks.num_tokens - (start + row) * tokens) :, :] = 0
            with np.errstate(over="ignore"):
                sums[row] += (block * weights).sum(dtype=np.uint64)
    return sums


def _results(
    *finished_recving: str, failed: Iterable[str] = ()
) -> KVConnectorTransferResults:
    """A connector's transfer results with these loads finished."""
    return KVConnectorTransferResults(
        finished_recving=set(finished_recving), failed_recving=set(failed)
    )


def _finish(pending: PendingKVChecksums | None) -> KVChecksumRecord:
    """Copy the checksums to host as the model runner does, and wait."""
    assert pending is not None
    record = pending.enqueue_async_cpu_copy()
    if torch.accelerator.is_available():
        torch.accelerator.synchronize()
    return record


def _send_record(worker: KVChecksumWorker, blocks=BLOCKS) -> KVChecksumRecord:
    worker.bind(KVChecksumScheduled(reqs_to_send={"req": blocks}))
    return _finish(worker.post_forward(_results(), set()))


def _send(worker: KVChecksumWorker, blocks=BLOCKS):
    return _send_record(worker, blocks).checksums["req"]


def _recv(worker: KVChecksumWorker, blocks=BLOCKS):
    worker.bind(KVChecksumScheduled(reqs_to_recv={"req": blocks}))
    record = _finish(worker.post_forward(_results("req"), set()))
    return record.checksums["req"]


@pytest.mark.cpu_test
@pytest.mark.parametrize("platform_supported", [False, True])
@pytest.mark.parametrize("depth", [0, 1, 2])
def test_unsupported_setups_fail_validation(monkeypatch, platform_supported, depth):
    """Enabling KV checksums where they cannot run fails startup rather than
    silently leaving loads unverified."""
    monkeypatch.setattr(
        checksum, "kv_checksum_platform_supported", lambda: platform_supported
    )
    connector: dict[str, Any] = {
        "kv_connector": "NixlConnector",
        "kv_role": "kv_consumer",
        "enable_kv_checksum": True,
    }
    for _ in range(depth):
        connector = {
            "kv_connector": "MultiConnector",
            "kv_role": "kv_consumer",
            "kv_connector_extra_config": {"connectors": [connector]},
        }
    config = KVTransferConfig(**connector)
    if platform_supported:
        VllmConfig(kv_transfer_config=config)
    else:
        with pytest.raises(ValueError, match="need Triton"):
            VllmConfig(kv_transfer_config=config)


@pytest.mark.cpu_test
def test_kv_checksum_validates_derived_offload_connector():
    with pytest.raises(
        NotImplementedError, match="Offload.*Connector.*enable_kv_checksum"
    ):
        VllmConfig(
            cache_config=CacheConfig(kv_offloading_size=1),
            kv_transfer_config=KVTransferConfig(enable_kv_checksum=True),
        )


@pytest.mark.cpu_test
def test_sliding_window_transfer_blocks():
    """Sliding-window groups keep one block more than the tokens they retain
    span; full-attention groups keep all blocks (0)."""
    full_group = _group(_spec(2))
    assert sliding_window_transfer_blocks(full_group) == 0

    sw_aligned = _group(
        _spec(2, block_size=16),
        manager_config=SlidingWindowManager.config(sliding_window=32),
    )
    assert sliding_window_transfer_blocks(sw_aligned) == 3

    sw_mtp = _group(
        _spec(2, block_size=16),
        manager_config=SlidingWindowManager.config(
            sliding_window=32, extra_retained_tokens=3
        ),
    )
    assert sliding_window_transfer_blocks(sw_mtp) == 4


@pytest.mark.cpu_test
def test_checksum_payload_roundtrip_and_bounds_validation():
    """KVChecksumPayload round-trips valid payloads and rejects invalid version
    or out-of-bounds header and group fields."""
    payload = KVChecksumPayload(
        tp_size=2,
        num_tokens=40,
        groups={0: (12345, 16, 1, np.array([11, 22], dtype=np.uint64))},
    )
    decoded = KVChecksumPayload.from_bytes(payload.to_bytes())
    assert decoded.tp_size == 2
    assert decoded.num_tokens == 40
    fp, block_size, start, values = decoded.groups[0]
    assert (fp, block_size, start) == (12345, 16, 1)
    np.testing.assert_array_equal(values, np.array([11, 22], dtype=np.uint64))

    for bad_obj, pattern in [
        ((2, 1, 16, [(0, 1, 16, 0, b"\x00" * 8)]), "unsupported version"),
        ((1, 0, 16, [(0, 1, 16, 0, b"\x00" * 8)]), "invalid tp_size"),
        ((1, -2, 16, [(0, 1, 16, 0, b"\x00" * 8)]), "invalid tp_size"),
        ((1, 1, -1, [(0, 1, 16, 0, b"\x00" * 8)]), "invalid num_tokens"),
        ((1, 1, 16, [(0, 1, 0, 0, b"\x00" * 8)]), "invalid block_size"),
        ((1, 1, 16, [(0, 1, -16, 0, b"\x00" * 8)]), "invalid block_size"),
        ((1, 1, 16, [(0, 1, 16, -1, b"\x00" * 8)]), "invalid start"),
    ]:
        with pytest.raises(ValueError, match=pattern):
            KVChecksumPayload.from_bytes(msgspec.msgpack.encode(bad_obj))


@_NEEDS_TRITON
@pytest.mark.parametrize("pcp_rank,tp_rank", [(0, 0), (0, 1), (1, 0)])
def test_only_the_first_worker_passes_on_received_checksums(pcp_rank, tp_rank):
    """Every consumer worker's connector receives the producer's checksums;
    the scheduler needs them once."""
    worker = _worker(
        _config(_group(_spec(2))),
        {_name(0): _cache(_logical_kv(heads=2))},
        pcp_rank=pcp_rank,
        pcp_size=2,
        tp_rank=tp_rank,
        tp_size=2,
    )
    results = _results("req")
    results.kv_checksums = {"req": b"checksums"}
    pending = worker.post_forward(results, set())
    if pcp_rank == tp_rank == 0:
        assert _finish(pending).received == {"req": b"checksums"}
    else:
        # Nothing else to report this step.
        assert pending is None


@_NEEDS_TRITON
@pytest.mark.parametrize("token_major", [False, True])
def test_checksum_matches_definition(token_major):
    logical = _logical_kv(heads=2)
    worker = _worker(
        _config(_group(_spec(2))),
        {_name(0): _cache(logical, token_major=token_major)},
    )
    [group] = _send(worker).values()
    assert group.start == 0 and group.replica_keys == [(1, 0)]
    np.testing.assert_array_equal(group.values[:, 0], _reference({0: logical}))


@_NEEDS_TRITON
@pytest.mark.parametrize("token_major", [False, True])
def test_tp_shards_sum_to_unsharded_checksum(token_major):
    """Each TP rank weighs its heads by their global index, so the shards'
    partial checksums add up to the unsharded definition."""
    logical = _logical_kv(heads=4)
    total = np.zeros(3, dtype=np.uint64)
    for rank in range(2):
        cache = _cache(logical[:, 2 * rank : 2 * rank + 2], token_major=token_major)
        worker = _worker(
            _config(_group(_spec(2))),
            {_name(0): cache},
            tp_rank=rank,
            tp_size=2,
            uniform_kv_heads=4,
        )
        [group] = _send(worker).values()
        total += group.values[:, 0]
    np.testing.assert_array_equal(total, _reference({0: logical}))


@_NEEDS_TRITON
def test_pp_stages_sum_to_whole_model_checksum():
    """PP stages hold different layers; with model-wide layer numbers their
    partial checksums add up to the whole model's."""
    layers = {0: _logical_kv(heads=2, seed=1), 1: _logical_kv(heads=2, seed=2)}
    total = np.zeros(3, dtype=np.uint64)
    for number, kv in layers.items():
        worker = _worker(
            _config(_group(_spec(2), _name(number))), {_name(number): _cache(kv)}
        )
        total += _send(worker)[0].values[:, 0]
    np.testing.assert_array_equal(total, _reference(layers))


@_NEEDS_TRITON
def test_group_fingerprints_sum_over_pp_stages():
    """A group's fingerprint summed over PP stages does not depend on how its
    layers are split, and changes with the layers it holds."""

    def fingerprint(*stages: tuple[int, ...]) -> int:
        total = 0
        for numbers in stages:
            names = [_name(n) for n in numbers]
            caches = {name: _cache(_logical_kv(heads=2)) for name in names}
            worker = _worker(_config(_group(_spec(2), *names)), caches)
            total += _send_record(worker).fingerprints[0]
        return total % 2**64

    assert fingerprint((0, 1)) == fingerprint((0,), (1,))
    assert fingerprint((0, 1)) != fingerprint((0, 2))


@_NEEDS_TRITON
def test_gqa_replicas_are_checked_per_replica():
    """With more TP ranks than KV heads, consecutive ranks replicate a head.
    A producer sums only replica 0 (other replicas report the request with no
    checksums); a consumer reports each replica so every copy can be checked
    against the same unsharded value."""
    logical = _logical_kv(heads=2)
    expected = _reference({0: logical})
    workers = [
        _worker(
            _config(_group(_spec(1))),
            {_name(0): _cache(logical[:, rank // 2 : rank // 2 + 1])},
            tp_rank=rank,
            tp_size=4,
            uniform_kv_heads=2,
        )
        for rank in range(4)
    ]

    sent = [_send(worker) for worker in workers]
    assert sent[1] == sent[3] == {}
    assert sent[0][0].replica_keys == sent[2][0].replica_keys == [(2, 0)]
    np.testing.assert_array_equal(
        sent[0][0].values[:, 0] + sent[2][0].values[:, 0], expected
    )

    received = [_recv(worker)[0] for worker in workers]
    assert [c.replica_keys for c in received] == [
        [(2, 0)],
        [(2, 1)],
        [(2, 0)],
        [(2, 1)],
    ]
    for replica in range(2):
        np.testing.assert_array_equal(
            received[replica].values[:, 0] + received[replica + 2].values[:, 0],
            expected,
        )


@_NEEDS_TRITON
def test_replicas_save_the_same_block_checksums():
    """Ranks that replicate a head save the same checksum for a block, so a
    store can keep one copy that every replica checks its load against."""
    logical = _logical_kv(heads=2)
    saved = []
    for rank in range(4):
        worker = _worker(
            _config(_group(_spec(1))),
            {_name(0): _cache(logical[:, rank // 2 : rank // 2 + 1])},
            tp_rank=rank,
            tp_size=4,
            uniform_kv_heads=2,
        )
        checksums = worker.init_block_checksums()
        worker.save_block_checksums([(0, 0, [3, 1], [b"block0hash", b"block1hash"])])
        saved.append(checksums.cpu())

    assert torch.equal(saved[0], saved[1])
    assert torch.equal(saved[2], saved[3])
    assert not torch.equal(saved[0], saved[2])


def _mla_spec(declared: bool = True) -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=2 * HEAD_SIZE,
        head_size_v=0,
        dtype=torch.bfloat16,
        max_tp_shards=1 if declared else None,
    )


@_NEEDS_TRITON
@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize("pcp_size", [1, 2])
def test_mla_replicas_are_checked_per_replica(declared, pcp_size):
    """A cache with one TP shard (MLA) is replicated on every rank, as its
    spec declares (max_tp_shards=1) or its type implies, whatever the model's
    KV head count (above 1 in Kimi-K3's config)."""
    spec = _mla_spec(declared)
    logical = _logical_kv(heads=1)
    workers = [
        _worker(
            _config(_group(spec)),
            {_name(0): _cache(logical)},
            tp_rank=tp,
            tp_size=2,
            pcp_rank=pcp,
            pcp_size=pcp_size,
            uniform_kv_heads=8,
        )
        for pcp, tp in product(range(pcp_size), range(2))
    ]
    assert all(_send(worker) == {} for worker in workers[1:])
    [group] = _send(workers[0]).values()
    assert group.replica_keys == [(len(workers), 0)]
    for rank, worker in enumerate(workers):
        [received] = _recv(worker).values()
        assert received.replica_keys == [(len(workers), rank)]
        np.testing.assert_array_equal(received.values[:, 0], _reference({0: logical}))


@_NEEDS_TRITON
@pytest.mark.parametrize("dcp_size", [2, 4])
@pytest.mark.parametrize("interleave", [1, 4, BLOCK_SIZE])
def test_dcp_shards_and_replicas_match_logical_kv(dcp_size, interleave):
    """DCP shards one group across ranks while another stays replicated.
    The last sharded block can leave entire ranks without valid tokens."""
    spec = _mla_spec()
    config = _config(_group(spec), _group(replace(spec, dcp_sharded=False), _name(1)))
    sharded = _logical_kv(heads=1, tokens=BLOCK_SIZE * dcp_size)
    replicated = _logical_kv(heads=1, seed=1)
    # [block, head, round, rank, token within round, cell]
    shards = sharded.unflatten(2, (-1, dcp_size, interleave))
    ids = [3, 1] if dcp_size == 2 else [3]
    blocks = KVChecksumBlocks(BLOCKS.num_tokens, {0: (0, ids), 1: BLOCKS.groups[0]})
    workers = [
        _worker(
            config,
            {
                _name(0): _cache(shards.select(3, rank % dcp_size).flatten(2, 3)),
                _name(1): _cache(replicated),
            },
            tp_rank=rank,
            tp_size=4,
            dcp=DCPLayout(rank % dcp_size, dcp_size, interleave),
        )
        for rank in range(4)
    ]
    sent = [_send(w, blocks) for w in workers]
    assert [i for i, groups in enumerate(sent) if 0 in groups] == list(range(dcp_size))
    assert [i for i, groups in enumerate(sent) if 1 in groups] == [0]
    np.testing.assert_array_equal(sent[0][1].values[:, 0], _reference({1: replicated}))
    expected = _reference({0: sharded}, blocks)
    np.testing.assert_array_equal(
        sum(group[0].values[:, 0] for group in sent if 0 in group), expected
    )
    checks = _sum_replicas([_recv(w, blocks)[0] for w in workers], len(ids))
    assert len(checks) == 4 // dcp_size
    for check in checks:
        np.testing.assert_array_equal(check, expected)


@_NEEDS_TRITON
def test_misplaced_tokens_and_layers_change_the_checksum():
    """The same bytes in the wrong place (two tokens or two layers swapped)
    give a different checksum."""
    first, second = _logical_kv(heads=2, seed=1), _logical_kv(heads=2, seed=2)
    group = _group(_spec(2), _name(0), _name(1))

    def checksum_vals(layer0, layer1):
        caches = {_name(0): _cache(layer0), _name(1): _cache(layer1)}
        return _send(_worker(_config(group), caches))[0].values[:, 0]

    baseline = checksum_vals(first, second)
    swapped_tokens = first.clone()
    swapped_tokens[3, :, [0, 1]] = first[3, :, [1, 0]]
    assert checksum_vals(swapped_tokens, second)[0] != baseline[0]
    assert not np.array_equal(checksum_vals(second, first), baseline)


@_NEEDS_TRITON
def test_slots_past_num_tokens_are_ignored():
    """Writes past num_tokens in the last block (decode or draft tokens) do not
    change the checksum; writes to a valid slot do."""
    cache = _cache(_logical_kv(heads=2))
    worker = _worker(_config(_group(_spec(2))), {_name(0): cache})
    before = _send(worker)[0].values.copy()

    cache.view(torch.uint8)[4, :, 8:] ^= 0xFF
    np.testing.assert_array_equal(_send(worker)[0].values, before)

    cache.view(torch.uint8)[4, 1, 7, 3] ^= 0x01
    after = _send(worker)[0].values
    np.testing.assert_array_equal(after[:2], before[:2])
    assert not np.array_equal(after[2], before[2])


@_NEEDS_TRITON
def test_kernel_block_split_matches_definition():
    logical = _logical_kv(heads=2)
    worker = _worker(
        _config(_group(_spec(2))), {_name(0): _cache(logical, kernel_split=2)}
    )
    np.testing.assert_array_equal(
        _send(worker)[0].values[:, 0], _reference({0: logical})
    )


@_NEEDS_TRITON
def test_checksums_add_up_across_block_sizes():
    """Blocks of 16 tokens add up to the 32-token blocks holding the same
    tokens, also where the last one is partial, so producers and consumers
    with different block sizes can compare."""
    small = _logical_kv(heads=2)
    large = (
        small.view(NUM_BLOCKS // 2, 2, 2, BLOCK_SIZE, CELL_BYTES)
        .transpose(1, 2)
        .reshape(NUM_BLOCKS // 2, 2, 2 * BLOCK_SIZE, CELL_BYTES)
        .repeat(2, 1, 1, 1)  # As many blocks as the config.
    )
    small_worker = _worker(_config(_group(_spec(2))), {_name(0): _cache(small)})
    large_spec = _spec(2, block_size=2 * BLOCK_SIZE)
    large_worker = _worker(_config(_group(large_spec)), {_name(0): _cache(large)})
    num_tokens = 4 * BLOCK_SIZE + 8
    small_values = _send(
        small_worker, KVChecksumBlocks(num_tokens, {0: (0, [0, 1, 2, 3, 4])})
    )[0].values[:, 0]
    large_values = _send(
        large_worker, KVChecksumBlocks(num_tokens, {0: (0, [0, 1, 2])})
    )[0].values[:, 0]
    np.testing.assert_array_equal(
        np.add.reduceat(small_values, [0, 2, 4]), large_values
    )


@_NEEDS_TRITON
def test_requests_and_groups_of_one_step_are_checksummed_together():
    """Loads of several requests and groups finishing in one step, starting
    past the first block and ending in partial blocks, match the definition.
    Each group's rows are read from one shared copy, after a group with an odd
    number of rows."""
    first, second = _logical_kv(heads=2, seed=1), _logical_kv(heads=2, seed=2)
    worker = _worker(
        _config(_group(_spec(2), _name(0)), _group(_spec(2), _name(1))),
        {_name(0): _cache(first), _name(1): _cache(second)},
    )
    reqs = {
        "a": KVChecksumBlocks(
            num_tokens=40, groups={0: (1, [3, 1]), 1: (0, [2, 5, 0])}
        ),
        "b": KVChecksumBlocks(num_tokens=21, groups={0: (1, [2])}),
    }
    worker.bind(KVChecksumScheduled(reqs_to_recv=reqs))
    record = _finish(worker.post_forward(_results(*reqs), set()))
    for req_id, blocks in reqs.items():
        for group_id, (start, block_ids) in blocks.groups.items():
            kv = first if group_id == 0 else second
            group_blocks = KVChecksumBlocks(blocks.num_tokens, {0: (start, block_ids)})
            np.testing.assert_array_equal(
                record.checksums[req_id][group_id].values[:, 0],
                _reference({group_id: kv}, group_blocks),
            )


@_NEEDS_TRITON
def test_kv_sharing_layers_counted_once():
    """A KV-sharing layer aliasing its target's cache is counted once, under
    the target's layer number."""
    first, second = _logical_kv(heads=2, seed=1), _logical_kv(heads=2, seed=2)
    shared = _cache(first)
    worker = _worker(
        _config(_group(_spec(2), _name(0), _name(1), _name(2))),
        {_name(0): shared, _name(1): _cache(second), _name(2): shared},
    )
    np.testing.assert_array_equal(
        _send(worker)[0].values[:, 0], _reference({0: first, 1: second})
    )


@_NEEDS_TRITON
def test_caches_of_one_layer_take_consecutive_slices():
    """Distinct caches with one layer number (e.g. an attention's KV and its
    indexer's) are all covered: the second, in layer name order, takes the
    heads after the first's."""
    kv, index = _logical_kv(heads=2, seed=1), _logical_kv(heads=2, seed=2)
    index_name = "model.layers.0.self_attn.indexer.k_cache"
    worker = _worker(
        _config(_group(_spec(2), index_name, _name(0))),
        {_name(0): _cache(kv), index_name: _cache(index)},
    )
    np.testing.assert_array_equal(
        _send(worker)[0].values[:, 0], _reference({0: torch.cat([kv, index], 1)})
    )


@_NEEDS_TRITON
@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize("tp_size", [2, 4])
def test_replicated_indexer_cache_sums_across_tp(tp_size, declared):
    """As in MiniMax-M3: per layer, attention KV of 2 heads (sharded at TP2,
    replicated at TP4) and an indexer cache of one head held whole by every
    rank, as its spec declares (max_tp_shards=1) or its MLA spec type
    implies. Producer shards sum to the definition with each head counted
    once, and every consumer replica check equals it."""
    kv, index = _logical_kv(heads=2, seed=1), _logical_kv(heads=1, seed=2)
    index_name = "model.layers.0.self_attn.indexer.k_cache"
    index_spec = MLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=HEAD_SIZE,
        dtype=torch.bfloat16,
        max_tp_shards=1 if declared else None,
    )
    mgr_cfg = FullAttentionManager.config()
    group = KVCacheGroup.from_layers(
        {
            _name(0): KVCacheLayerConfig(mgr_cfg, _spec(1)),
            index_name: KVCacheLayerConfig(mgr_cfg, index_spec),
        }
    )
    head_replicas = tp_size // 2
    workers = [
        _worker(
            _config(group),
            {
                _name(0): _cache(kv[:, rank // head_replicas :][:, :1]),
                index_name: _cache(index),
            },
            tp_rank=rank,
            tp_size=tp_size,
        )
        for rank in range(tp_size)
    ]
    expected = _reference({0: torch.cat([kv, index], 1)})
    with np.errstate(over="ignore"):
        sent = sum(
            group.values.sum(axis=1, dtype=np.uint64)
            for worker in workers
            for group in _send(worker).values()
        )
    np.testing.assert_array_equal(sent, expected)
    received = [_recv(worker)[0] for worker in workers]
    checks = _sum_replicas(received, len(expected))
    assert len(checks) == tp_size
    for check in checks:
        np.testing.assert_array_equal(check, expected)


_LOGICAL = _logical_kv(heads=2)


def _bf16_cache(blocks: int, tokens: int = BLOCK_SIZE) -> torch.Tensor:
    return torch.zeros(
        blocks, 2, tokens, 2 * HEAD_SIZE, dtype=torch.bfloat16, device=DEVICE
    )


def _misaligned_cache() -> torch.Tensor:
    """A cache view starting 2 bytes into its storage."""
    flat = _bf16_cache(NUM_BLOCKS).flatten()
    return torch.cat([flat[:1], flat])[1:].view_as(_bf16_cache(NUM_BLOCKS))


def _mamba_name(layer: int) -> str:
    return f"model.layers.{layer}.linear_attn"


MAMBA_SHAPES = ((4, 8), (2, 8), (5,))
MAMBA_DTYPES = (torch.bfloat16, torch.float32, torch.float32)
MAMBA_STATE_BYTES = (64, 64, 20)
MAMBA_BLOCKS = KVChecksumBlocks(num_tokens=39, groups={0: (0, [3])})


def _mamba_spec(shapes=MAMBA_SHAPES, dtypes=MAMBA_DTYPES, **kwargs) -> MambaSpec:
    return MambaSpec(block_size=10000, shapes=shapes, dtypes=dtypes, **kwargs)


def _mamba_cache(
    content_bytes: int, page_bytes: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """A Mamba layer's `[blocks, 1, 1, content]` int8 cache view over padded
    pages, and the underlying `[blocks, page]` uint8 buffer on the device."""
    gen = torch.Generator().manual_seed(seed)
    pages = torch.randint(
        0, 256, (NUM_BLOCKS, page_bytes), generator=gen, dtype=torch.uint8
    ).to(DEVICE)
    view = pages.as_strided((NUM_BLOCKS, 1, 1, content_bytes), (page_bytes, 1, 1, 1))
    return view.view(torch.int8), pages


def _mamba_reference(rank_pages: list[torch.Tensor], block_id: int) -> np.uint64:
    """The definition for the undeclared states of a `_mamba_spec` layer 2: each
    state of each TP rank is a slice of unsigned pieces of its dtype."""
    total = np.uint64(0)
    slice_index = 2 * MAX_KV_HEADS_PER_LAYER
    offset = 0
    for num_bytes, dtype in zip(MAMBA_STATE_BYTES, MAMBA_DTYPES, strict=True):
        for pages in rank_pages:
            raw = pages[block_id, offset : offset + num_bytes].cpu().numpy()
            pieces = raw.view(f"<u{dtype.itemsize}").astype(np.uint64)
            weights = 2 * np.arange(len(pieces), dtype=np.uint64) + np.uint64(1)
            with np.errstate(over="ignore"):
                total += np.uint64(2 * slice_index + 1) * (pieces * weights).sum()
            slice_index += 1
        offset += num_bytes
    return total


@_NEEDS_TRITON
@pytest.mark.parametrize(
    "make_group, make_caches, worker_kwargs",
    [
        (
            lambda: _group(
                _mamba_spec(((8,),), (torch.int8,)),
                _mamba_name(0),
                manager_config=MambaManager.config(),
            ),
            lambda: {_mamba_name(0): _mamba_cache(8, 8)[0]},
            {},
        ),
        (
            lambda: _group(_spec(2, num_head_slots=2)),
            lambda: {_name(0): _cache(_LOGICAL)},
            {},
        ),
        (
            lambda: _group(_spec(2), host_resident=True),
            lambda: {_name(0): _cache(_LOGICAL)},
            {},
        ),
        # One head per rank: sharded or replicated is unknown without a
        # model-wide KV head count.
        (
            lambda: _group(_spec(1)),
            lambda: {_name(0): _cache(_LOGICAL[:, :1])},
            {"tp_size": 2, "uniform_kv_heads": None},
        ),
        # These ranks hold different heads, so cannot shard one head's tokens.
        (
            lambda: _group(_spec(1)),
            lambda: {_name(0): _cache(_LOGICAL[:, :1])},
            {"tp_size": 2, "dcp": DCPLayout(0, 2, 1)},
        ),
        (
            lambda: _group(_spec(2)),
            lambda: {_name(0): _bf16_cache(NUM_BLOCKS + 1)},
            {},
        ),
        (
            lambda: _group(_spec(2)),
            lambda: {_name(0): _misaligned_cache()},
            {},
        ),
        (
            lambda: _group(_spec(2)),
            lambda: {_name(0): _bf16_cache(NUM_BLOCKS, tokens=BLOCK_SIZE // 2)},
            {},
        ),
        (
            lambda: _group(_spec(2), "attn"),
            lambda: {"attn": _cache(_LOGICAL)},
            {},
        ),
        # Under PP these could be on different stages, numbered apart.
        (
            lambda: _group(_spec(2), _name(0), "mtp.layers.0.attn"),
            lambda: {_name(0): _cache(_LOGICAL), "mtp.layers.0.attn": _cache(_LOGICAL)},
            {},
        ),
    ],
    ids=[
        "mamba-state-dtype",
        "packed-head-slots",
        "host-resident",
        "unknown-replication",
        "dcp-spans-different-heads",
        "block-count",
        "misaligned",
        "kernel-blocks-do-not-tile",
        "no-layer-number",
        "layer-number-of-two-modules",
    ],
)
def test_unsupported_groups_are_skipped(make_group, make_caches, worker_kwargs):
    """Unsupported groups are left out while other groups are checksummed."""
    good = _name(9)
    caches = {**make_caches(), good: _cache(_LOGICAL)}
    worker = _worker(
        _config(make_group(), _group(_spec(2, dcp_sharded=False), good)),
        caches,
        **worker_kwargs,
    )
    blocks = KVChecksumBlocks(
        num_tokens=40, groups={0: (0, [3, 1, 4]), 1: (0, [3, 1, 4])}
    )
    record = _send_record(worker, blocks)
    assert record.skipped_groups == {0}
    checksums = record.checksums["req"]
    assert set(checksums) == {1}
    # Rank 0 holds the model's first heads, so its part covers only those.
    np.testing.assert_array_equal(checksums[1].values[:, 0], _reference({9: _LOGICAL}))


@pytest.mark.cpu_test
def test_store_rejects_unsupported_prefix_group():
    group = _group(_spec(2, num_head_slots=2))
    worker = _worker(_config(group), {_name(0): _LOGICAL.view(torch.bfloat16)})
    with pytest.raises(ValueError, match="KV cache group 0"):
        worker.init_block_checksums()


@pytest.mark.cpu_test
def test_store_allows_groups_without_local_target_layers():
    packed = _spec(2, num_head_slots=2)
    ring = _group(packed, manager_config=CircularBufferManager.config())
    draft = _group(packed, _name(1))
    other_stage = _group(packed, _name(2)).for_layers(())
    caches = {_name(i): _LOGICAL.view(torch.bfloat16) for i in range(2)}
    worker = _worker(_config(ring, draft, other_stage), caches, draft_layers={_name(1)})
    assert worker.init_block_checksums().shape == (NUM_BLOCKS,)


@_NEEDS_TRITON
def test_recv_checksummed_only_when_its_load_finishes():
    """A request to receive is checksummed in the step its load finishes, not
    before, and is dropped if the load fails or the request ends."""
    worker = _worker(_config(_group(_spec(2))), {_name(0): _cache(_LOGICAL)})
    worker.bind(
        KVChecksumScheduled(reqs_to_recv={"a": BLOCKS, "b": BLOCKS, "c": BLOCKS})
    )
    assert worker.post_forward(_results(), set()) is None

    worker.bind(None)
    record = _finish(worker.post_forward(_results("a", "b", "c", failed={"b"}), {"c"}))
    assert set(record.checksums) == {"a"}

    worker.bind(None)
    assert worker.post_forward(_results("b", "c"), set()) is None


@_NEEDS_TRITON
def test_delayed_store_load_and_pd_load_in_one_step():
    """The same group can have store tags and P/D replica columns in one step."""
    worker = _worker(_config(_group(_spec(2))), {_name(0): _cache(_LOGICAL)})
    worker.init_block_checksums()
    worker.save_block_checksums([(0, 1, [1], [b"abcdefgh"])])
    stored = KVChecksumBlocks(num_tokens=32, groups={0: (1, [1])}, offloaded=True)
    worker.bind(KVChecksumScheduled(reqs_to_recv={"store": stored}))
    assert worker.post_forward(_results(), set()) is None

    worker.bind(KVChecksumScheduled(reqs_to_recv={"pd": BLOCKS}))
    record = _finish(worker.post_forward(_results("pd", "store"), set()))
    tag = int.from_bytes(b"abcdefgh", "little") ^ record.fingerprints[0]
    np.testing.assert_array_equal(record.checksums["store"][0].values, [tag])
    np.testing.assert_array_equal(
        record.checksums["pd"][0].values[:, 0], _reference({0: _LOGICAL})
    )
    assert worker.post_forward(_results("store"), set()) is None


@_NEEDS_TRITON
def test_send_and_finished_load_in_one_step():
    """A step that both finishes a load and finishes a request to send
    reports the checksums of both, in every group."""
    worker = _worker(_config(_group(_spec(2))), {_name(0): _cache(_LOGICAL)})
    worker.bind(
        KVChecksumScheduled(
            reqs_to_send={"send": BLOCKS}, reqs_to_recv={"recv": BLOCKS}
        )
    )
    record = _finish(worker.post_forward(_results("recv"), set()))
    expected = _reference({0: _LOGICAL})
    for req_id in ("send", "recv"):
        np.testing.assert_array_equal(
            record.checksums[req_id][0].values[:, 0], expected
        )


@_NEEDS_TRITON
def test_draft_layers_are_not_checksummed():
    """Drafter layers are left out of their group's checksums and
    fingerprint, and a group of drafter layers only is not checksummed (nor
    reported as skipped)."""
    draft = "drafter.layers.1.self_attn.attn"
    target_only = _worker(_config(_group(_spec(2))), {_name(0): _cache(_LOGICAL)})
    caches = {_name(0): _cache(_LOGICAL), draft: _cache(_logical_kv(2, seed=9))}
    worker = _worker(
        _config(_group(_spec(2), _name(0), draft), _group(_spec(2), draft)),
        caches,
        draft_layers={draft},
    )
    blocks = KVChecksumBlocks(
        num_tokens=BLOCKS.num_tokens, groups={0: BLOCKS.groups[0], 1: BLOCKS.groups[0]}
    )
    record = _send_record(worker, blocks)
    assert set(record.checksums["req"]) == {0}
    np.testing.assert_array_equal(
        record.checksums["req"][0].values[:, 0], _reference({0: _LOGICAL})
    )
    assert record.fingerprints[0] == _send_record(target_only).fingerprints[0]
    assert not record.skipped_groups


@_NEEDS_TRITON
def test_outputs_serialize_and_aggregate_across_workers():
    """Workers' records are plain host data that serialize for the scheduler
    (deepcopy goes through the same path as pickling), and the aggregator
    merges every worker's records."""
    logical = _logical_kv(heads=4)
    outputs = []
    for pcp, rank in product(range(2), repeat=2):
        worker = _worker(
            _config(_group(_spec(2))),
            {_name(0): _cache(logical[:, 2 * rank : 2 * rank + 2])},
            pcp_rank=pcp,
            pcp_size=2,
            tp_rank=rank,
            tp_size=2,
            uniform_kv_heads=4,
        )
        worker.bind(KVChecksumScheduled(reqs_to_send={"req": BLOCKS}))
        kv_output = KVConnectorOutput(
            kv_checksums=[_finish(worker.post_forward(_results(), set()))]
        )
        assert not kv_output.is_empty()
        outputs.append(
            copy.deepcopy(ModelRunnerOutput.with_kv_conn_output_only(kv_output))
        )

    merged = KVOutputAggregator(expected_finished_count=4).aggregate(outputs)
    assert merged is not None and merged.kv_connector_output is not None
    records = merged.kv_connector_output.kv_checksums
    assert records is not None
    assert sorted(r.rank for r in records) == list(product([0], range(2), range(2)))
    total = sum(
        r.checksums["req"][0].values[:, 0] for r in records if r.checksums["req"]
    )
    np.testing.assert_array_equal(total, _reference({0: logical}))


def _mamba_worker(
    spec: MambaSpec, cache: torch.Tensor, tp_rank: int = 0, tp_size: int = 1
) -> KVChecksumWorker:
    return _worker(
        _config(_group(spec, _mamba_name(2))),
        {_mamba_name(2): cache},
        tp_rank=tp_rank,
        tp_size=tp_size,
    )


@_NEEDS_TRITON
def test_mamba_checksum_covers_every_state():
    """Connectors transfer a page's states whole, so a change in any of them
    changes the checksum, while page padding does not."""
    cache, pages = _mamba_cache(content_bytes=148, page_bytes=160)
    worker = _mamba_worker(_mamba_spec(), cache)
    expected = _mamba_reference([pages], 3)
    assert _send(worker, MAMBA_BLOCKS)[0].values[0, 0] == expected

    pages[3, 148:] ^= 0xFF
    assert _send(worker, MAMBA_BLOCKS)[0].values[0, 0] == expected
    for last_byte in np.cumsum(MAMBA_STATE_BYTES) - 1:
        pages[3, last_byte] ^= 1
        assert _send(worker, MAMBA_BLOCKS)[0].values[0, 0] != expected
        pages[3, last_byte] ^= 1


@_NEEDS_TRITON
def test_undeclared_mamba_states_sum_over_tp_shards():
    """States that a layer does not declare how to split are one slice per
    TP shard."""
    caches = [_mamba_cache(148, 160, seed=rank) for rank in range(2)]
    with np.errstate(over="ignore"):
        total = sum(
            _send(_mamba_worker(_mamba_spec(), cache, rank, 2), MAMBA_BLOCKS)[0].values[
                0, 0
            ]
            for rank, (cache, _) in enumerate(caches)
        )
    assert total == _mamba_reference([pages for _, pages in caches], 3)


@_NEEDS_TRITON
def test_tp_replicated_mamba_states_are_checked_per_replica():
    """Of a state every TP rank holds whole, a producer sends one copy and a
    consumer checks each."""
    spec = _mamba_spec(tp_replicated=True)
    for rank in range(2):
        cache, pages = _mamba_cache(148, 160, seed=rank)
        worker = _mamba_worker(spec, cache, rank, 2)
        assert list(_send(worker, MAMBA_BLOCKS)) == ([0] if rank == 0 else [])
        [received] = _recv(worker, MAMBA_BLOCKS).values()
        assert received.replica_keys == [(2, rank)]
        assert received.values[0, 0] == _mamba_reference([pages], 3)


@pytest.mark.cpu_test
def test_mamba_fingerprint_identifies_the_global_states():
    """Loads are only compared when both sides hold the same states: any TP
    size if the state is replicated, the same one if its split is unknown."""

    def fingerprint(tp_size: int = 1, **kwargs) -> int:
        spec = replace(_mamba_spec(), **kwargs)
        return _group_fingerprint(_group(spec, _mamba_name(2)), tp_size)

    assert fingerprint(block_size=4096) == fingerprint()
    assert fingerprint(shapes=((4, 8), (2, 8), (6,))) != fingerprint()
    assert fingerprint(tp_size=2) != fingerprint()
    assert fingerprint(2, tp_replicated=True) == fingerprint(tp_replicated=True)


@_NEEDS_TRITON
@pytest.mark.parametrize("conv_layout", ["DS", "SD"])
@pytest.mark.parametrize("name", list(MAMBA_LAYERS))
def test_mamba_layers_match_across_tp_and_conv_layout(name, conv_layout):
    """The components that real layers declare give one checksum and
    fingerprint for any TP size and conv layout, and for every replica of the
    B and C of a Mamba2 layer with one group."""

    def records(tp_size: int, conv_layout: str):
        workers = []
        for rank in range(tp_size):
            spec, pages = mamba_rank_pages(name, tp_size, rank, NUM_BLOCKS, conv_layout)
            cache = pages.to(DEVICE).view(torch.int8)[:, None, None]
            workers.append(_mamba_worker(spec, cache, rank, tp_size))
        sent = [_send_record(worker, MAMBA_BLOCKS) for worker in workers]
        with np.errstate(over="ignore"):
            total = sum(
                group.values.sum(dtype=np.uint64)
                for record in sent
                for group in record.checksums["req"].values()
            )
        received = [_recv(worker, MAMBA_BLOCKS)[0] for worker in workers]
        return total, sent[0].fingerprints[0], _sum_replicas(received, 1)

    expected, expected_fingerprint, _ = records(1, "DS")
    for tp_size in (1, 2, 4):
        total, fingerprint, checks = records(tp_size, conv_layout)
        assert (total, fingerprint) == (expected, expected_fingerprint)
        assert len(checks) == (tp_size if name == "mamba2-1-group" else 1)
        assert all(check[0] == expected for check in checks)


@pytest.mark.cpu_test
def test_mamba_component_with_uneven_replicas_is_unsupported():
    """Shards that TP ranks cannot hold evenly have no known replicas."""
    part = ComponentSpec(block_size=16, state_content_bytes=4, max_tp_shards=3)
    spec = _mamba_spec(((1,),), (torch.float32,), component_specs=(("state", part),))
    with pytest.raises(_UnsupportedGroupError, match="does not divide TP 4"):
        _mamba_components(spec, 4)
