# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV checksums end to end through a producer's and a consumer's schedulers
with real checksum workers, for NIXL pull (checksums in kv_transfer_params),
NIXL push and Mooncake (checksums in the connector's messages): the consumer
accepts a correct load whatever the TP and PP sizes, and handles a corrupted or
unverifiable one per kv_load_failure_policy."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pybase64 as base64
import pytest
import torch

from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_checksum.checksum import (
    KVChecksumBlocks,
    KVChecksumGroup,
    KVChecksumRecord,
    kv_checksum_platform_supported,
)
from vllm.distributed.kv_transfer.kv_checksum.kernels import DCPLayout
from vllm.distributed.kv_transfer.kv_checksum.scheduler import (
    KV_TRANSFER_PARAMS_KEY,
    KVChecksumPayload,
    KVChecksumScheduler,
    _Pending,
    _Unverified,
)
from vllm.distributed.kv_transfer.kv_checksum.worker import KVChecksumWorker
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    MooncakeLookupResult,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import FinishReason, Request, RequestStatus

from .utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_group,
    mamba_layer_spec,
    mamba_rank_pages,
)

# KV checksums are computed by a Triton kernel, on CUDA, ROCm or XPU.
_NEEDS_TRITON = pytest.mark.skipif(
    not kv_checksum_platform_supported(), reason="needs a GPU with Triton"
)

DEVICE = current_platform.device_type

BLOCK_SIZE = 16
NUM_BLOCKS = 32
NUM_TOKENS = 40  # Three blocks, the last one partial.
HEADS = 2
CELL_BYTES = 32  # K + V of 8 bf16 values.
# The checksummed group's layers, split across PP stages.
LAYERS = ["model.layers.0.self_attn.attn", "model.layers.1.self_attn.attn"]
# A second group, standing in for one a worker cannot checksum.
EXTRA_LAYER = "model.layers.2.self_attn.attn"
# A Mamba (GDN) layer: conv 4 x 8 bf16 and ssm 2 x 8 fp32 per TP rank, 128
# bytes of transferred state in 160-byte padded pages.
MAMBA_LAYER = "model.layers.3.linear_attn"
MAMBA_SPEC = MambaSpec(
    block_size=BLOCK_SIZE,
    shapes=((4, 8), (2, 8)),
    dtypes=(torch.bfloat16, torch.float32),
    mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
)
MAMBA_STATE_BYTES, MAMBA_PAGE_BYTES = 128, 160
MAMBA_SPEC_BLOCKS = 1


def _kv_cache_config(
    heads: int,
    layers: list[str],
    extra_group: bool = False,
    mamba_spec: MambaSpec | None = None,
    block_size: int = BLOCK_SIZE,
    mla: bool = False,
    dcp_size: int = 1,
) -> KVCacheConfig:
    spec_cls = MLAAttentionSpec if mla else AttentionSpec
    spec = spec_cls(
        block_size=block_size,
        num_kv_heads=heads,
        head_size=16 if mla else 8,
        dtype=torch.bfloat16,
        max_tp_shards=1 if mla else None,
    )
    groups = [make_kv_cache_group(layers, spec)]
    if extra_group:
        groups.append(make_kv_cache_group([EXTRA_LAYER], spec))
    if mamba_spec is not None:
        groups.append(
            make_kv_cache_group(
                [MAMBA_LAYER],
                mamba_spec,
                manager_config=MambaManager.config(
                    enable_prefix_caching=True, num_speculative_blocks=1
                ),
            )
        )
    return KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        hash_block_size=block_size * dcp_size,
    )


class _Engine:
    """A scheduler and its workers' checksum workers over one logical KV cache
    per layer, standing in for the model runner and the connector's
    transfers."""

    def __init__(
        self,
        kv_role: str,
        connector: str = "NixlConnector",
        tp_size: int = 1,
        pp_size: int = 1,
        policy: str = "fail",
        extra_group: str | None = None,
        mamba: bool | str = False,
        block_size: int = BLOCK_SIZE,
        checksum: bool = True,
        mla: bool = False,
        pcp_size: int = 1,
        dcp_size: int = 1,
    ):
        """`extra_group`: None, or whether the workers can checksum a second
        group ("covered"), skip it for lack of a cache ("skipped"), or leave
        it out as it holds a drafter layer ("draft").
        `mamba`: add a Mamba group, as hybrid models have, of `MAMBA_SPEC` or
        of the named one of `MAMBA_LAYERS`."""
        vllm_config = create_vllm_config(
            kv_connector=connector,
            kv_role=kv_role,
            block_size=block_size,
            kv_load_failure_policy=policy,
        )
        kv_transfer_config = vllm_config.kv_transfer_config
        assert kv_transfer_config is not None
        kv_transfer_config.enable_kv_checksum = checksum
        parallel = vllm_config.parallel_config
        parallel.tensor_parallel_size = tp_size
        parallel.pipeline_parallel_size = pp_size
        parallel.prefill_context_parallel_size = pcp_size
        parallel.decode_context_parallel_size = dcp_size
        if mamba:
            vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
        stages = [LAYERS[i::pp_size] for i in range(pp_size)]
        has_extra = extra_group is not None
        self.mamba = mamba
        mamba_spec = MAMBA_SPEC if mamba else None
        if isinstance(mamba, str):
            mamba_spec = mamba_layer_spec(mamba, tp_size, "DS")
        self.tp_size = tp_size
        self.connector = connector
        heads = 1 if mla else HEADS
        replicas = max(1, tp_size // heads)
        heads_per_rank = max(1, heads // tp_size)
        scheduler_config, *worker_configs = [
            _kv_cache_config(
                heads_per_rank, layers, has_extra, mamba_spec, block_size, mla, dcp_size
            )
            for layers in [LAYERS, *stages]
        ]
        vllm_config.adjust_dcp_kv_cache_interleave_size(
            scheduler_config.kv_cache_groups
        )
        self.mamba_group = len(scheduler_config.kv_cache_groups) - 1 if mamba else None
        self.block_size = block_size * dcp_size
        self.scheduler = create_scheduler(
            vllm_config,
            kv_cache_config=scheduler_config,
            scheduler_block_size=self.block_size,
        )
        # Logical [blocks, heads, tokens, cell] bytes shared by all ranks.
        self.kv = {
            layer: torch.zeros(
                NUM_BLOCKS,
                heads,
                self.block_size,
                CELL_BYTES,
                dtype=torch.uint8,
                device=DEVICE,
            )
            for layer in LAYERS
        }
        # Per TP rank, the Mamba layer's state pages (its own shard).
        self.states = [
            torch.zeros(
                NUM_BLOCKS, 2 * MAMBA_PAGE_BYTES, dtype=torch.uint8, device=DEVICE
            )
            for _ in range(tp_size)
        ]
        self.workers = []
        for pp_rank, layers in enumerate(stages):
            for rank in range(pcp_size * tp_size):
                pcp_rank, tp_rank = divmod(rank, tp_size)
                dcp_rank = rank % dcp_size
                first = tp_rank // replicas * heads_per_rank
                head_slice = slice(first, first + heads_per_rank)
                # NIXL interleaves one physical block at a time.
                tokens = slice(dcp_rank * block_size, (dcp_rank + 1) * block_size)
                caches = {
                    layer: self.kv[layer][:, head_slice, tokens].view(torch.bfloat16)
                    for layer in layers
                }
                if extra_group in ("covered", "draft"):
                    caches[EXTRA_LAYER] = torch.zeros_like(caches[layers[0]])
                if mamba_spec is not None:
                    content = mamba_spec.state_content_size_bytes
                    state = self.states[tp_rank][:, :content]
                    caches[MAMBA_LAYER] = state.view(torch.int8)[:, None, None, :]
                self.workers.append(
                    KVChecksumWorker(
                        worker_configs[pp_rank],
                        caches,
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                        pp_rank=pp_rank,
                        uniform_kv_heads=heads,
                        pcp_rank=pcp_rank,
                        pcp_size=pcp_size,
                        dcp=DCPLayout(
                            dcp_rank, dcp_size, parallel.cp_kv_cache_interleave_size
                        ),
                        draft_layer_names=frozenset(
                            [EXTRA_LAYER] if extra_group == "draft" else []
                        ),
                    )
                )

    def write_mamba_layer_state(self, block_id: int) -> None:
        """Write each rank's part of one global state of `MAMBA_LAYERS`."""
        for rank, state in enumerate(self.states):
            _, [page] = mamba_rank_pages(self.mamba, self.tp_size, rank, 1)
            state[block_id, : len(page)] = page.to(DEVICE)

    def schedule(self) -> SchedulerOutput:
        output = self.scheduler.schedule()
        for worker in self.workers:
            worker.bind(output.kv_checksum_scheduled)
        return output

    def finish_step(
        self,
        output: SchedulerOutput,
        finished_recving: set[str] | None = None,
        received: dict[str, bytes] | None = None,
    ):
        """Run the workers' post_forward and the scheduler's update.

        `received`: checksums the connector received with the loads.
        """
        checksums = []
        for worker in self.workers:
            pending = worker.post_forward(
                KVConnectorTransferResults(
                    finished_recving=finished_recving or set(),
                    kv_checksums=received or {},
                ),
                output.finished_req_ids,
            )
            if pending is not None:
                checksums.append(pending.enqueue_async_cpu_copy())
        if checksums:
            # The copies are asynchronous; the model runner also waits for them
            # before the scheduler reads the values.
            torch.accelerator.synchronize()
        requests = [self.scheduler.requests[i] for i in output.num_scheduled_tokens]
        model_runner_output = create_model_runner_output(requests)
        # Like the model runner, sample nothing for a prefill not yet done.
        for i, request in enumerate(requests):
            if request.is_prefill_chunk:
                model_runner_output.sampled_token_ids[i] = []
        model_runner_output.kv_connector_output = KVConnectorOutput(
            finished_recving=finished_recving, kv_checksums=checksums or None
        )
        return self.scheduler.update_from_output(output, model_runner_output)


def _block_ids(output: SchedulerOutput, req_id: str, send: bool) -> tuple[int, list]:
    scheduled = output.kv_checksum_scheduled
    assert scheduled is not None
    blocks = (scheduled.reqs_to_send if send else scheduled.reqs_to_recv)[req_id]
    return blocks.groups[0]


@dataclass
class _Transfer:
    """What a prefilled request hands its consumer."""

    # The consumer request's kv_transfer_params.
    params: dict[str, Any]
    # Checksums the producer's connector sends itself, if it does.
    sent: bytes | None
    # The producer's blocks, by position.
    block_ids: list[int]
    # The producer's Mamba state block, if any.
    state_block: int | None = None


def _state_block(
    engine: _Engine, output: SchedulerOutput, req_id: str, send: bool
) -> int | None:
    """The request's running-state block: its Mamba group's checksummed block
    at position 0, skipping the trailing speculative scratch slot."""
    if engine.mamba_group is None:
        return None
    row = engine.scheduler.kv_cache_manager.get_blocks(req_id).blocks
    state_block = row[engine.mamba_group][-1 - MAMBA_SPEC_BLOCKS]
    scheduled = output.kv_checksum_scheduled
    assert scheduled is not None
    blocks = (scheduled.reqs_to_send if send else scheduled.reqs_to_recv)[req_id]
    assert blocks.groups[engine.mamba_group] == (0, [state_block.block_id])
    return state_block.block_id


def _prefill(producer: _Engine, request: Request) -> _Transfer:
    """Prefill `request` on the producer, leaving the KV in its blocks."""
    if producer.connector in ("MooncakeConnector", "NixlPushConnector"):
        assert request.kv_transfer_params is not None
        request.kv_transfer_params["transfer_id"] = f"xfer-{request.request_id}"
    producer.scheduler.add_request(request)
    # Prefill may take several steps (e.g. hybrid managers align chunks to blocks).
    output = producer.schedule()
    for _ in range(NUM_TOKENS):
        scheduled = output.kv_checksum_scheduled
        if scheduled is not None and request.request_id in scheduled.reqs_to_send:
            break
        producer.finish_step(output)
        output = producer.schedule()
    else:
        raise AssertionError("the prefill never finished")
    _, block_ids = _block_ids(output, request.request_id, send=True)
    state_block = _state_block(producer, output, request.request_id, send=True)
    gen = torch.Generator().manual_seed(0)
    for kv in producer.kv.values():
        for block_id in block_ids:
            kv[block_id] = torch.randint(
                0, 256, kv[block_id].shape, generator=gen, dtype=torch.uint8
            )
    if state_block is not None and isinstance(producer.mamba, str):
        producer.write_mamba_layer_state(state_block)
    elif state_block is not None:
        for state in producer.states:
            state[state_block, :MAMBA_STATE_BYTES] = torch.randint(
                0, 256, (MAMBA_STATE_BYTES,), generator=gen, dtype=torch.uint8
            )
    [engine_output] = producer.finish_step(output)[0].outputs
    assert engine_output.finish_reason == FinishReason.LENGTH
    # Connectors that send the checksums themselves get them in the next
    # step's metadata.
    meta = producer.schedule().kv_connector_metadata
    if producer.connector == "MooncakeConnector":
        # The router sends the request to both sides; the producer returns
        # no kv_transfer_params.
        assert engine_output.kv_transfer_params is None
        params = {
            "do_remote_decode": False,
            "transfer_id": f"xfer-{request.request_id}",
            "remote_engine_id": "producer",
            "remote_bootstrap_addr": "http://producer:8998",
        }
        sent = getattr(meta, "kv_checksums", {}).get(request.request_id)
    else:
        params = engine_output.kv_transfer_params
        assert params is not None
        assert KV_TRANSFER_PARAMS_KEY in params
        sent = getattr(meta, "push_finished_kv_checksums", {}).get(request.request_id)
        assert (sent is not None) == (producer.connector == "NixlPushConnector")
        if sent is not None:
            # In push mode the proxy sends the consumer's request without the
            # producer's response, so the checksums reach it with the KV.
            params = {
                **{k: v for k, v in params.items() if k != KV_TRANSFER_PARAMS_KEY},
                "transfer_id": f"xfer-{request.request_id}",
            }
    return _Transfer(params, sent, block_ids, state_block)


def _copy_blocks(
    producer: _Engine,
    consumer: _Engine,
    transfer: _Transfer,
    start: int,
    block_ids: list[int],
) -> None:
    """The connector's transfer: the producer's tokens into the consumer's
    blocks at the same token positions."""
    p_size, c_size = producer.block_size, consumer.block_size
    for layer, kv in consumer.kv.items():
        for position, block_id in enumerate(block_ids, start):
            for token in range(position * c_size, (position + 1) * c_size):
                if token // p_size < len(transfer.block_ids):
                    remote_block_id = transfer.block_ids[token // p_size]
                    kv[block_id, :, token % c_size] = producer.kv[layer][
                        remote_block_id, :, token % p_size
                    ]


def _load(
    producer: _Engine,
    consumer: _Engine,
    request: Request,
    transfer: _Transfer,
    corrupt: str | None = None,
    early: bool = False,
):
    """Start the load of `request` on the consumer, copy the producer's
    blocks into the consumer's, and report the load finished with the
    checksums the producer's connector sent, if any, or a step before it
    finishes if `early`."""
    request.kv_transfer_params = {**transfer.params, "do_remote_prefill": True}
    consumer.scheduler.add_request(request)
    output = consumer.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    if output.kv_checksum_scheduled is None:
        # Checksums-off control: read the same allocated blocks directly.
        start = 0
        rows = consumer.scheduler.kv_cache_manager.get_blocks(request.request_id).blocks
        block_ids = [block.block_id for block in rows[0]]
        state_block = None
    else:
        start, block_ids = _block_ids(output, request.request_id, send=False)
        state_block = _state_block(consumer, output, request.request_id, send=False)
    stale_block = (
        consumer.kv[LAYERS[1]][block_ids[-1]].clone()
        if corrupt == "stale-block"
        else None
    )
    _copy_blocks(producer, consumer, transfer, start, block_ids)
    if state_block is not None and isinstance(consumer.mamba, str):
        consumer.write_mamba_layer_state(state_block)
    elif state_block is not None and transfer.state_block is not None:
        for rank, state in enumerate(consumer.states):
            src = producer.states[rank % len(producer.states)][transfer.state_block]
            state[state_block, :MAMBA_STATE_BYTES] = src[:MAMBA_STATE_BYTES]
    if stale_block is not None:
        # Emulate NIXL reporting DONE while one descriptor is still queued:
        # this destination block still holds the previous request's KV.
        consumer.kv[LAYERS[1]][block_ids[-1]].copy_(stale_block)
    if corrupt == "kv":
        consumer.kv[LAYERS[1]][block_ids[-1], 0, 0, 0] ^= 1
    elif corrupt == "mamba":
        assert state_block is not None
        consumer.states[0][state_block, 0] ^= 1
    received = {request.request_id: transfer.sent} if transfer.sent else None
    if early:
        consumer.finish_step(output, received=received)
        output, received = consumer.schedule(), None
    return consumer.finish_step(output, {request.request_id}, received)


CONNECTORS = pytest.mark.parametrize(
    "connector",
    ["NixlConnector", "NixlPushConnector", "MooncakeConnector"],
    ids=["nixl-pull", "nixl-push", "mooncake"],
)


def _error_ids(engine_outputs) -> set[str]:
    return {
        o.request_id
        for outputs in engine_outputs.values()
        for o in outputs.outputs
        if o.finish_reason == FinishReason.ERROR
    }


def _cpu_scheduler(kv_cache_config: KVCacheConfig) -> KVChecksumScheduler:
    vllm_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(enable_kv_checksum=True),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
    )
    return KVChecksumScheduler(
        vllm_cfg,  # type: ignore[arg-type]
        SimpleNamespace(kv_cache_config=kv_cache_config),  # type: ignore[arg-type]
        connector=None,  # type: ignore[arg-type]
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "sent_start, sent_values",
    [
        # Producer starts after consumer's first loaded block (missing block 0).
        (1, np.array([22, 33], dtype=np.uint64)),
        # Producer stops before consumer's last loaded block (missing block 2).
        (0, np.array([11, 22], dtype=np.uint64)),
    ],
    ids=["missing-leading-block", "missing-trailing-block"],
)
def test_partial_producer_coverage_fails_closed_unit(sent_start, sent_values):
    """If the producer's checksums cover only a subset of the consumer's
    loaded blocks, _compare_group fails closed as _Unverified rather than
    silently ignoring uncovered blocks."""
    sched = _cpu_scheduler(_kv_cache_config(HEADS, LAYERS))
    group_checksum = KVChecksumGroup(
        start=0,
        replica_keys=[(1, 0)],
        values=np.array([[11], [22], [33]], dtype=np.uint64),
    )
    record = KVChecksumRecord(
        rank=(0, 0, 0),
        fingerprints={0: 999},
        skipped_groups=frozenset(),
        checksums={"req": {0: group_checksum}},
    )
    expected = KVChecksumPayload(
        tp_size=1,
        num_tokens=NUM_TOKENS,
        groups={0: (999, BLOCK_SIZE, sent_start, sent_values)},
    )
    pending = _Pending(
        blocks=KVChecksumBlocks(num_tokens=NUM_TOKENS, groups={0: (0, [1, 2, 3])}),
        expected=expected,
        reports={record.rank: ({0: group_checksum}, record)},
    )
    with pytest.raises(
        _Unverified, match="producer checksums do not cover all loaded blocks"
    ):
        sched._compare_group(pending, expected, 0, skipped=False)


@pytest.mark.cpu_test
def test_mamba_group_clips_speculative_scratch_slot_unit():
    """KVChecksumScheduler._blocks selects the running-state Mamba slot at
    position 0 (clipping speculative scratch blocks), and a load where every
    group is skipped still fails closed as unverified."""
    hybrid_cfg = _kv_cache_config(HEADS, LAYERS, mamba_spec=MAMBA_SPEC)
    hybrid_sched = _cpu_scheduler(hybrid_cfg)
    blocks = KVCacheBlocks(
        blocks=(
            [KVCacheBlock(block_id=1), KVCacheBlock(block_id=2)],
            [KVCacheBlock(block_id=3), KVCacheBlock(block_id=4)],
        )
    )
    checksum_blocks = hybrid_sched._blocks(blocks, 0, 2 * BLOCK_SIZE)
    assert checksum_blocks.groups == {0: (0, [1, 2]), 1: (0, [3])}

    mamba_only_cfg = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group([MAMBA_LAYER], MAMBA_SPEC)],
    )
    mamba_only_sched = _cpu_scheduler(mamba_only_cfg)
    mamba_blocks = mamba_only_sched._blocks(
        KVCacheBlocks(blocks=([KVCacheBlock(block_id=1)],)), 0, BLOCK_SIZE
    )
    assert mamba_blocks.groups == {0: (0, [1])}

    record = KVChecksumRecord(
        rank=(0, 0, 0),
        fingerprints={},
        skipped_groups=frozenset({0}),
        checksums={"req": {}},
    )
    pending = _Pending(
        blocks=mamba_blocks,
        expected=KVChecksumPayload(tp_size=1, num_tokens=BLOCK_SIZE, groups={}),
        reports={record.rank: ({}, record)},
    )
    mismatches, unverified = mamba_only_sched._compare(pending)
    assert not mismatches
    assert [e.reason for e in unverified] == ["no loaded group can be checksummed"]


@_NEEDS_TRITON
@pytest.mark.parametrize(
    "producer_tp_pp,consumer_tp_pp",
    [((1, 1), (1, 1)), ((2, 1), (1, 1)), ((1, 1), (2, 1)), ((1, 1), (4, 1))]
    + [((1, 2), (1, 1)), ((2, 2), (1, 1))],
    ids=lambda tp_pp: f"tp{tp_pp[0]}pp{tp_pp[1]}",
)
@CONNECTORS
def test_correct_load_is_verified(connector, producer_tp_pp, consumer_tp_pp):
    """Checksums and group fingerprints sum over TP shards and PP stages, and a
    consumer with replicated heads (TP 4, 2 heads) checks every replica, so
    any TP and PP pairing verifies."""
    (p_tp, p_pp), (c_tp, c_pp) = producer_tp_pp, consumer_tp_pp
    producer = _Engine("kv_producer", connector, tp_size=p_tp, pp_size=p_pp)
    consumer = _Engine("kv_consumer", connector, tp_size=c_tp, pp_size=c_pp)
    transfer = _prefill(producer, create_request(1, NUM_TOKENS, do_remote_decode=True))

    request = create_request(1, NUM_TOKENS, do_remote_prefill=True)
    assert not _error_ids(_load(producer, consumer, request, transfer))
    consumer.schedule()
    assert request.status == RequestStatus.RUNNING


@_NEEDS_TRITON
def test_correct_load_is_verified_with_consumer_pp():
    """Consumer PP stages sum checksums and group fingerprints across stages."""
    producer = _Engine("kv_producer", "MooncakeConnector", tp_size=1, pp_size=1)
    consumer = _Engine("kv_consumer", "MooncakeConnector", tp_size=2, pp_size=2)
    transfer = _prefill(producer, create_request(1, NUM_TOKENS, do_remote_decode=True))

    request = create_request(1, NUM_TOKENS, do_remote_prefill=True)
    assert not _error_ids(_load(producer, consumer, request, transfer))
    consumer.schedule()
    assert request.status == RequestStatus.RUNNING


@_NEEDS_TRITON
@pytest.mark.parametrize("corrupt", [False, True])
@pytest.mark.parametrize(
    "producer_block_size,consumer_block_size", [(16, 32), (32, 16)]
)
@pytest.mark.parametrize(
    "connector", ["NixlConnector", "NixlPushConnector"], ids=["nixl-pull", "nixl-push"]
)
def test_different_block_sizes_are_compared(
    connector, producer_block_size, consumer_block_size, corrupt
):
    """With different block sizes the smaller blocks' checksums are summed
    and compared with the larger ones, including the last partial block."""
    producer = _Engine("kv_producer", connector, block_size=producer_block_size)
    consumer = _Engine("kv_consumer", connector, block_size=consumer_block_size)
    transfer = _prefill(producer, create_request(1, NUM_TOKENS, do_remote_decode=True))

    request = create_request(1, NUM_TOKENS, do_remote_prefill=True)
    engine_outputs = _load(
        producer, consumer, request, transfer, "kv" if corrupt else None
    )
    assert _error_ids(engine_outputs) == ({request.request_id} if corrupt else set())


@_NEEDS_TRITON
@pytest.mark.parametrize(
    "p_tp,pcp,p_dcp,c_dcp",
    [(2, 1, 2, 1), (1, 2, 2, 2), (2, 2, 1, 1), (1, 1, 1, 2)],
    ids=["dcp-to-plain", "pcp-dcp-to-dcp", "replicated-pcp-to-plain", "plain-to-dcp"],
)
@pytest.mark.parametrize("corrupt", [False, True])
def test_context_parallel_load(p_tp, pcp, p_dcp, c_dcp, corrupt):
    """Replicated PCP and token-sharded DCP cover the same logical MLA blocks."""
    producer = _Engine(
        "kv_producer", mla=True, tp_size=p_tp, pcp_size=pcp, dcp_size=p_dcp
    )
    consumer = _Engine("kv_consumer", mla=True, tp_size=c_dcp, dcp_size=c_dcp)
    transfer = _prefill(
        producer,
        create_request(
            1, NUM_TOKENS, block_size=producer.block_size, do_remote_decode=True
        ),
    )
    if corrupt:
        # The first token on rank 1 of a DCP-sharded cache.
        block, token = divmod(BLOCK_SIZE, producer.block_size)
        producer.kv[LAYERS[1]][transfer.block_ids[block], 0, token, 0] ^= 1
    request = create_request(
        1, NUM_TOKENS, block_size=consumer.block_size, do_remote_prefill=True
    )
    outputs = _load(producer, consumer, request, transfer)
    assert _error_ids(outputs) == ({request.request_id} if corrupt else set())


@_NEEDS_TRITON
@pytest.mark.parametrize("fault", ["padding", "last-token", "missing-report"])
def test_dcp_padding_rank(fault):
    """A DCP rank holding only padding contributes zero but must still report."""
    producer = _Engine("kv_producer", mla=True)
    consumer = _Engine("kv_consumer", mla=True, tp_size=2, dcp_size=2)
    n = BLOCK_SIZE - 1
    transfer = _prefill(producer, create_request(1, n, do_remote_decode=True))
    if fault == "padding":
        consumer.kv[LAYERS[1]][:, 0, BLOCK_SIZE, 0] ^= 1
    elif fault == "last-token":
        producer.kv[LAYERS[1]][transfer.block_ids[0], 0, n - 1, 0] ^= 1
    else:
        consumer.workers.pop()
    request = create_request(
        1, n, block_size=consumer.block_size, do_remote_prefill=True
    )
    outputs = _load(producer, consumer, request, transfer)
    assert _error_ids(outputs) == (
        set() if fault == "padding" else {request.request_id}
    )


@_NEEDS_TRITON
@pytest.mark.parametrize(
    "connector,producer_block_size,producer_dcp,prefix,verified",
    [
        ("NixlConnector", 16, 1, 16, True),
        ("NixlPushConnector", 32, 1, 16, False),
        ("NixlConnector", 16, 2, 16, False),
        ("NixlConnector", 16, 2, 32, True),
    ],
)
def test_prefix_hit_verifies_only_loaded_blocks(
    connector, producer_block_size, producer_dcp, prefix, verified
):
    """A local prefix hit must end on a producer block boundary, including
    when DCP makes the producer's logical blocks larger."""
    producer = _Engine(
        "kv_producer",
        connector,
        block_size=producer_block_size,
        tp_size=producer_dcp,
        dcp_size=producer_dcp,
        mla=producer_dcp > 1,
    )
    consumer = _Engine("kv_consumer", connector, mla=producer_dcp > 1)
    transfer = _prefill(
        producer,
        create_request(
            1, NUM_TOKENS, prefix, block_size=producer.block_size, do_remote_decode=True
        ),
    )

    local = create_request(2, NUM_TOKENS, prefix, max_tokens=1)
    consumer.scheduler.add_request(local)
    consumer.finish_step(consumer.schedule())
    request = create_request(1, NUM_TOKENS, prefix, do_remote_prefill=True)
    request.kv_transfer_params = {**transfer.params, "do_remote_prefill": True}
    consumer.scheduler.add_request(request)
    output = consumer.schedule()
    start, block_ids = _block_ids(output, request.request_id, send=False)
    assert start == prefix // BLOCK_SIZE
    assert len(block_ids) == 3 - start
    _copy_blocks(producer, consumer, transfer, start, block_ids)
    received = {request.request_id: transfer.sent} if transfer.sent else None
    engine_outputs = consumer.finish_step(output, {request.request_id}, received)
    assert _error_ids(engine_outputs) == (set() if verified else {request.request_id})


@_NEEDS_TRITON
def test_partial_producer_coverage_is_unverified(caplog_vllm):
    """If the producer's payload covers only a prefix of the consumer's loaded
    blocks, verification fails closed as unverified even if the covered prefix
    matches and an uncovered block is stale."""
    producer = _Engine("kv_producer", "NixlConnector")
    consumer = _Engine("kv_consumer", "NixlConnector", policy="fail")
    transfer = _prefill(producer, create_request(1, NUM_TOKENS, do_remote_decode=True))
    orig = KVChecksumPayload.from_bytes(
        base64.b64decode(transfer.params[KV_TRANSFER_PARAMS_KEY])
    )
    truncated = KVChecksumPayload(
        orig.tp_size,
        orig.num_tokens,
        {
            gid: (fp, bsz, start, np.array(vals[:1], dtype=np.uint64, copy=True))
            for gid, (fp, bsz, start, vals) in orig.groups.items()
        },
    )
    transfer.params[KV_TRANSFER_PARAMS_KEY] = base64.b64encode(
        truncated.to_bytes()
    ).decode("ascii")

    request = create_request(1, NUM_TOKENS, do_remote_prefill=True)
    engine_outputs = _load(producer, consumer, request, transfer, corrupt="stale-block")
    assert _error_ids(engine_outputs) == {request.request_id}
    assert "producer checksums do not cover all loaded blocks" in caplog_vllm.text


@_NEEDS_TRITON
@pytest.mark.parametrize("fault", ["corrupt", "no-checksums", "malformed"])
@pytest.mark.parametrize("policy", ["fail", "recompute"])
@CONNECTORS
def test_bad_load_follows_failure_policy(connector, fault, policy, caplog_vllm):
    """A corrupted load, or one with missing or malformed checksums, is a KV
    load failure: the request fails, or recomputes its prompt locally."""
    producer = _Engine("kv_producer", connector)
    consumer = _Engine("kv_consumer", connector, policy=policy)
    transfer = _prefill(producer, create_request(1, NUM_TOKENS, do_remote_decode=True))
    if fault == "no-checksums":
        transfer.params.pop(KV_TRANSFER_PARAMS_KEY, None)
        transfer.sent = None
    elif fault == "malformed":
        # Deeply nested msgpack, as a client could send in kv_transfer_params.
        malformed = b"\x94\x01\x01\x01" + b"\x91" * 100000 + b"\x01"
        if KV_TRANSFER_PARAMS_KEY in transfer.params:
            transfer.params[KV_TRANSFER_PARAMS_KEY] = base64.b64encode(
                malformed
            ).decode()
        else:
            transfer.sent = malformed

    request = create_request(1, NUM_TOKENS, do_remote_prefill=True)
    engine_outputs = _load(
        producer,
        consumer,
        request,
        transfer,
        corrupt="kv" if fault == "corrupt" else None,
    )
    if fault == "corrupt":
        assert "KV checksum mismatch" in caplog_vllm.text
    if policy == "fail":
        assert _error_ids(engine_outputs) == {request.request_id}
        assert request.status == RequestStatus.FINISHED_ERROR
    else:
        assert not _error_ids(engine_outputs)
        output = consumer.schedule()
        assert output.num_scheduled_tokens[request.request_id] == NUM_TOKENS


@_NEEDS_TRITON
@pytest.mark.parametrize("checksum", [False, True])
def test_early_done_stale_block_is_rejected_only_with_checksums(checksum, caplog_vllm):
    """An early NIXL DONE leaves a whole block stale; without checksums the
    request decodes with it, with checksums it takes the load-failure path."""
    producer = _Engine("kv_producer", "NixlConnector")
    consumer = _Engine("kv_consumer", "NixlConnector", checksum=checksum)
    transfer = _prefill(producer, create_request(1, NUM_TOKENS, do_remote_decode=True))
    request = create_request(1, NUM_TOKENS, do_remote_prefill=True)
    engine_outputs = _load(producer, consumer, request, transfer, "stale-block")
    if checksum:
        assert "KV checksum mismatch" in caplog_vllm.text
        assert _error_ids(engine_outputs) == {request.request_id}
        assert request.status == RequestStatus.FINISHED_ERROR
    else:
        assert not _error_ids(engine_outputs)
        consumer.schedule()
        assert request.status == RequestStatus.RUNNING


@_NEEDS_TRITON
@pytest.mark.parametrize("corrupt", [False, True])
@pytest.mark.parametrize(
    "connector",
    ["NixlPushConnector", "MooncakeConnector"],
    ids=["nixl-push", "mooncake"],
)
def test_checksums_received_before_the_load_finishes(connector, corrupt):
    """Connectors report the producer's checksums when they receive them,
    which may be a step before the load finishes."""
    producer = _Engine("kv_producer", connector)
    consumer = _Engine("kv_consumer", connector)
    transfer = _prefill(producer, create_request(1, NUM_TOKENS, do_remote_decode=True))
    assert transfer.sent is not None

    request = create_request(1, NUM_TOKENS, do_remote_prefill=True)
    engine_outputs = _load(
        producer,
        consumer,
        request,
        transfer,
        corrupt="kv" if corrupt else None,
        early=True,
    )
    assert _error_ids(engine_outputs) == ({request.request_id} if corrupt else set())


@_NEEDS_TRITON
@pytest.mark.parametrize("producer_group", ["skipped", "covered"])
def test_groups_skipped_on_both_sides_are_ignored(producer_group):
    """A group neither side can checksum (e.g. SSM state) is left out of the
    verdict; a group only one side checksums leaves the load unverified."""
    producer = _Engine("kv_producer", extra_group=producer_group)
    consumer = _Engine("kv_consumer", extra_group="skipped")
    transfer = _prefill(producer, create_request(1, NUM_TOKENS, do_remote_decode=True))

    request = create_request(1, NUM_TOKENS, do_remote_prefill=True)
    errors = _error_ids(_load(producer, consumer, request, transfer))
    assert errors == (set() if producer_group == "skipped" else {request.request_id})


@_NEEDS_TRITON
@pytest.mark.parametrize("producer_group", ["draft", "covered"])
def test_drafter_groups_are_ignored(producer_group):
    """A group of drafter layers only, which no worker checksums, is left out
    of the verdict, unless the producer checksums it."""
    producer = _Engine("kv_producer", extra_group=producer_group)
    consumer = _Engine("kv_consumer", extra_group="draft")
    transfer = _prefill(producer, create_request(1, NUM_TOKENS, do_remote_decode=True))

    request = create_request(1, NUM_TOKENS, do_remote_prefill=True)
    errors = _error_ids(_load(producer, consumer, request, transfer))
    assert errors == (set() if producer_group == "draft" else {request.request_id})


@_NEEDS_TRITON
@CONNECTORS
@pytest.mark.parametrize("corrupt", [None, "kv", "mamba"])
def test_hybrid_model_verifies_mamba_state(connector, corrupt):
    """In a hybrid model, each request's running Mamba state slot is verified
    alongside its attention KV: corrupting either one fails the load."""
    producer = _Engine("kv_producer", connector, mamba=True)
    consumer = _Engine("kv_consumer", connector, mamba=True)
    transfer = _prefill(producer, create_request(1, NUM_TOKENS, do_remote_decode=True))
    request = create_request(1, NUM_TOKENS, do_remote_prefill=True)
    errors = _error_ids(_load(producer, consumer, request, transfer, corrupt))
    assert errors == (set() if corrupt is None else {request.request_id})


@pytest.mark.cpu_test
def test_loads_reported_failed_are_not_verified():
    """A load the connector reports failed, by request or by its blocks, is
    left to the scheduler's own handling, even if it finishes in a later step."""
    sched = _cpu_scheduler(_kv_cache_config(HEADS, LAYERS))
    for req_id, block_ids in (
        ("invalid", [1, 2]),
        ("unverified", [3, 4]),
        ("failed", [5, 6]),
    ):
        sched._recvs[req_id] = _Pending(
            KVChecksumBlocks(num_tokens=2 * BLOCK_SIZE, groups={0: (0, block_ids)})
        )
    output = KVConnectorOutput(invalid_block_ids={2}, failed_recving={"failed"})
    sched.update_from_output(output)
    assert output.failed_recving == {"failed"}
    output = KVConnectorOutput(finished_recving={"invalid", "unverified", "failed"})
    sched.update_from_output(output)
    assert output.failed_recving == {"unverified"}


@_NEEDS_TRITON
def test_deferred_load_is_checksummed_once():
    """A load whose start waits for in-flight steps is checksummed like any
    other, although the connector only learns of it later."""
    producer = _Engine("kv_producer")
    consumer = _Engine("kv_consumer")
    transfer = _prefill(producer, create_request(1, NUM_TOKENS, do_remote_decode=True))
    scheduler = consumer.scheduler
    scheduler.defer_block_free = scheduler.defer_async_loads = True
    scheduler.sched_step_seq += 1

    request = create_request(1, NUM_TOKENS, do_remote_prefill=True)
    request.kv_transfer_params = {**transfer.params, "do_remote_prefill": True}
    scheduler.add_request(request)
    output = consumer.schedule()
    assert request.request_id in scheduler.deferred_loads
    start, block_ids = _block_ids(output, request.request_id, send=False)

    scheduler.processed_step_seq += 1
    scheduler._drain_deferred_loads()
    assert not scheduler.deferred_loads
    output = consumer.schedule()
    assert output.kv_checksum_scheduled is None
    _copy_blocks(producer, consumer, transfer, start, block_ids)
    assert not _error_ids(consumer.finish_step(output, {request.request_id}))


@_NEEDS_TRITON
@pytest.mark.parametrize("producer_tp, consumer_tp", [(1, 2), (2, 1)])
@pytest.mark.parametrize("corrupt", [None, "mamba"])
def test_declared_mamba_state_compared_across_tp_sizes(
    producer_tp, consumer_tp, corrupt
):
    """The state of a layer that declares its components, here Mamba2 with B and
    C replicated, is verified across producer and consumer TP sizes."""
    producer = _Engine("kv_producer", tp_size=producer_tp, mamba="mamba2-1-group")
    consumer = _Engine("kv_consumer", tp_size=consumer_tp, mamba="mamba2-1-group")
    transfer = _prefill(producer, create_request(1, NUM_TOKENS, do_remote_decode=True))
    request = create_request(1, NUM_TOKENS, do_remote_prefill=True)
    errors = _error_ids(_load(producer, consumer, request, transfer, corrupt))
    assert errors == (set() if corrupt is None else {request.request_id})


@_NEEDS_TRITON
def test_undeclared_mamba_state_is_unverified_across_tp_sizes(caplog_vllm):
    """Without component_specs, TP-sharded Mamba state differs across TP sizes
    and fails closed as unverified."""
    producer = _Engine("kv_producer", tp_size=1, mamba=True)
    consumer = _Engine("kv_consumer", tp_size=2, mamba=True)
    transfer = _prefill(producer, create_request(1, NUM_TOKENS, do_remote_decode=True))
    request = create_request(1, NUM_TOKENS, do_remote_prefill=True)
    errors = _error_ids(_load(producer, consumer, request, transfer))
    assert errors == {request.request_id}
    assert "a group holds other layers, dtypes or states" in caplog_vllm.text


def _producer_scheduler(num_speculative_tokens: int | None = None):
    config = create_vllm_config(
        kv_role="kv_producer", num_speculative_tokens=num_speculative_tokens
    )
    assert config.kv_transfer_config is not None
    config.kv_transfer_config.enable_kv_checksum = True
    return create_scheduler(config, num_blocks=NUM_BLOCKS)


@pytest.mark.cpu_test
def test_resumed_producers_checksum_current_prompt_blocks():
    """One producer recomputes the prompt and the other reuses it after preemption."""
    scheduler = _producer_scheduler()
    requests = [
        create_request(
            num_tokens=BLOCK_SIZE, common_prefix_len=BLOCK_SIZE, max_tokens=3
        )
        for _ in range(2)
    ]
    for request in requests:
        request.kv_transfer_params = {"do_remote_decode": True}
        scheduler.add_request(request)

    prefill = scheduler.schedule()
    scheduler.update_from_output(prefill, create_model_runner_output(requests))
    assert scheduler.reset_prefix_cache(reset_running_requests=True)

    resumed = scheduler.schedule()
    # Both replay one sampled token. Only the first recomputes the prompt.
    assert sorted(resumed.num_scheduled_tokens.values()) == [1, BLOCK_SIZE + 1]
    checksums = resumed.kv_checksum_scheduled
    assert checksums is not None
    assert set(checksums.reqs_to_send) == {req.request_id for req in requests}
    for request in requests:
        req_id = request.request_id
        (block_ids,) = scheduler.kv_cache_manager.get_block_ids(req_id)
        assert checksums.reqs_to_send[req_id] == KVChecksumBlocks(
            BLOCK_SIZE, {0: (0, block_ids[:1])}
        )

    scheduler.update_from_output(resumed, create_model_runner_output(requests))
    assert scheduler.schedule().kv_checksum_scheduled is None


@pytest.mark.cpu_test
def test_producer_checksum_excludes_speculative_padding():
    """A prefix hit leaves one prompt token and three speculative slots."""
    scheduler = _producer_scheduler(num_speculative_tokens=3)
    prefix = 2 * BLOCK_SIZE
    warmup = create_request(num_tokens=prefix, common_prefix_len=prefix, max_tokens=1)
    scheduler.add_request(warmup)
    prefill = scheduler.schedule()
    scheduler.update_from_output(prefill, create_model_runner_output([warmup]))

    request = create_request(
        num_tokens=prefix + 1, common_prefix_len=prefix, do_remote_decode=True
    )
    scheduler.add_request(request)
    output = scheduler.schedule()
    req_id = request.request_id
    assert output.num_scheduled_tokens[req_id] == 4
    assert len(output.scheduled_spec_decode_tokens[req_id]) == 3

    group = KVChecksumGroup(0, [(1, 0)], np.ones((3, 1), dtype=np.uint64))
    record = KVChecksumRecord((0, 0, 0), {req_id: {0: group}}, frozenset(), {0: 7})
    result = create_model_runner_output([request])
    result.kv_connector_output = KVConnectorOutput(kv_checksums=[record])
    (finished,) = scheduler.update_from_output(output, result)[0].outputs
    assert finished.kv_transfer_params is not None
    data = base64.b64decode(finished.kv_transfer_params[KV_TRANSFER_PARAMS_KEY])
    assert KVChecksumPayload.from_bytes(data).num_tokens == request.num_prompt_tokens


@_NEEDS_TRITON
def test_load_from_a_cache_tier_is_not_checksummed(monkeypatch):
    """A consumer request whose KV is loaded from a cache tier (e.g. by an
    offloading connector in a MultiConnector) rather than from its producer is
    not checksummed: the tier's KV need not match the producer's bit for bit."""
    producer = _Engine("kv_producer")
    consumer = _Engine("kv_consumer")
    transfer = _prefill(producer, create_request(1, NUM_TOKENS, do_remote_decode=True))
    monkeypatch.setattr(
        consumer.scheduler.connector,
        "get_external_cache_hit_sources",
        lambda request, num_tokens: {CacheHitSource.HOST: num_tokens},
    )

    request = create_request(1, NUM_TOKENS, do_remote_prefill=True)
    request.kv_transfer_params = {**transfer.params, "do_remote_prefill": True}
    consumer.scheduler.add_request(request)
    output = consumer.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert output.kv_checksum_scheduled is None


@pytest.fixture
def store_client():
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store."
        "scheduler.LookupKeyClient"
    ) as client:
        client.return_value.lookup.return_value = MooncakeLookupResult(2 * BLOCK_SIZE)
        yield client.return_value


def _pd_and_store_config(check_pd: bool, check_store: bool):
    config = create_vllm_config(kv_connector="MultiConnector")
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        enable_kv_checksum=check_pd,
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "NixlConnector", "kv_role": "kv_both"},
                {
                    "kv_connector": "MooncakeStoreConnector",
                    "kv_role": "kv_consumer",
                    "enable_kv_checksum": check_store,
                    "kv_connector_extra_config": {}
                    if check_store
                    else {"store_tp_size": 1},
                },
            ]
        },
    )
    return config


@pytest.mark.cpu_test
@pytest.mark.parametrize("check_pd", [True, False])
def test_kv_checksum_follows_pd_or_store_child(store_client, check_pd):
    config = _pd_and_store_config(check_pd, not check_pd)
    engine = create_scheduler(config, num_blocks=64)
    pd = create_request(num_tokens=64, do_remote_prefill=True)
    store = create_request(num_tokens=64)
    producer = create_request(num_tokens=64, do_remote_decode=True)
    store_client.lookup.side_effect = [
        MooncakeLookupResult(32),
        MooncakeLookupResult(32),
        MooncakeLookupResult(0),
    ]
    for request in (pd, store, producer):
        engine.add_request(request)
    output = engine.schedule()
    assert pd.status == store.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert producer.request_id in output.num_scheduled_tokens
    checksums = output.kv_checksum_scheduled
    assert checksums is not None
    assert set(checksums.reqs_to_recv) == {
        pd.request_id if check_pd else store.request_id
    }
    assert set(checksums.reqs_to_send) == ({producer.request_id} if check_pd else set())


def _resume_producer_from_store(store_client, prompt_tokens: int, tp_size: int):
    config = _pd_and_store_config(check_pd=True, check_store=True)
    config.parallel_config.tensor_parallel_size = tp_size
    scheduler = create_scheduler(
        config, kv_cache_config=_kv_cache_config(HEADS, LAYERS)
    )
    # Keep the producer running after it samples the first token.
    request = create_request(1, prompt_tokens, max_tokens=3)
    request.kv_transfer_params = {"do_remote_decode": True}
    req_id = request.request_id
    store_client.lookup.side_effect = [
        MooncakeLookupResult(0),
        MooncakeLookupResult(2 * BLOCK_SIZE),
    ]
    scheduler.add_request(request)
    prefill = scheduler.schedule()
    _block_ids(prefill, req_id, send=True)
    scheduler.update_from_output(prefill, create_model_runner_output([request]))
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    assert request.status == RequestStatus.PREEMPTED
    output = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    tags = np.array(
        [int.from_bytes(h[:8], "little") ^ 7 for h in request.block_hashes],
        dtype=np.uint64,
    )
    return scheduler, request, output, tags


@pytest.mark.cpu_test
@pytest.mark.parametrize("missing", [None, "rank", "group", "block"])
def test_resumed_store_load_requires_complete_coverage(store_client, missing):
    """After preemption the report belongs to the new load. Incomplete
    reports fail the load without evicting unverified KV."""
    scheduler, request, output, tags = _resume_producer_from_store(
        store_client, NUM_TOKENS, tp_size=2
    )
    req_id = request.request_id
    records = []
    for rank in range(2):
        if rank and missing == "rank":
            continue
        values = tags[:1] if rank and missing == "block" else tags
        groups = (
            {} if rank and missing == "group" else {0: KVChecksumGroup(0, [], values)}
        )
        records.append(
            KVChecksumRecord((0, 0, rank), {req_id: groups}, frozenset(), {0: 7})
        )
    result = create_model_runner_output([], finished_recving={req_id})
    assert result.kv_connector_output is not None
    result.kv_connector_output.kv_checksums = records
    errors = _error_ids(scheduler.update_from_output(output, result))
    assert errors == ({req_id} if missing else set())
    store_client.remove.assert_not_called()


@pytest.mark.cpu_test
@pytest.mark.parametrize("prompt_tokens", [2 * BLOCK_SIZE, NUM_TOKENS])
def test_resumed_producer_sends_fresh_checksums(store_client, prompt_tokens):
    """Checksum the current blocks once after a full or partial prompt hit."""
    scheduler, request, load, tags = _resume_producer_from_store(
        store_client, prompt_tokens, tp_size=1
    )
    req_id = request.request_id
    _, loaded_ids = _block_ids(load, req_id, send=False)
    result = create_model_runner_output([], finished_recving={req_id})
    assert result.kv_connector_output is not None
    group = KVChecksumGroup(0, [], tags)
    result.kv_connector_output.kv_checksums = [
        KVChecksumRecord((0, 0, 0), {req_id: {0: group}}, frozenset(), {0: 7})
    ]
    assert not _error_ids(scheduler.update_from_output(load, result))

    resumed = scheduler.schedule()
    start, ids = _block_ids(resumed, req_id, send=True)
    assert start == 0 and ids[: len(loaded_ids)] == loaded_ids
    values = np.arange(len(ids), dtype=np.uint64)
    group = KVChecksumGroup(0, [(1, 0)], values[:, None])
    result = create_model_runner_output([request])
    report = KVChecksumRecord((0, 0, 0), {req_id: {0: group}}, frozenset(), {0: 7})
    result.kv_connector_output = KVConnectorOutput(kv_checksums=[report])
    scheduler.update_from_output(resumed, result)

    decode = scheduler.schedule()
    assert decode.kv_checksum_scheduled is None
    result = create_model_runner_output([request])
    finished = scheduler.update_from_output(decode, result)
    params = finished[0].outputs[0].kv_transfer_params
    assert params is not None
    data = base64.b64decode(params[KV_TRANSFER_PARAMS_KEY])
    payload = KVChecksumPayload.from_bytes(data)
    assert payload.num_tokens == prompt_tokens
    np.testing.assert_array_equal(payload.groups[0][3], values)


@_NEEDS_TRITON
@pytest.mark.parametrize("fault", [None, "bit", "other_prefix", "checksum"])
def test_offloaded_kv_load_is_checked_against_its_checksums(store_client, fault):
    """A mismatch on any TP rank evicts exactly the affected prefix blocks."""
    engine = _Engine("kv_both", connector="MooncakeStoreConnector", tp_size=2)
    request = create_request(1, NUM_TOKENS)
    engine.scheduler.add_request(request)
    output = engine.schedule()
    start, ids = _block_ids(output, request.request_id, send=False)
    assert (start, len(ids)) == (0, 2)
    for kv in engine.kv.values():
        kv[ids] = torch.randint_like(kv[ids], 256)
    stored_for = create_request(2, NUM_TOKENS) if fault == "other_prefix" else request
    for worker in engine.workers:
        checksums = worker.init_block_checksums()
        worker.save_block_checksums([(0, start, ids, stored_for.block_hashes)])
    if fault == "bit":
        engine.kv[LAYERS[1]][ids[-1], 1, 0, 0] ^= 1
    if fault == "checksum":
        checksums[ids[-1]] ^= 1

    errors = _error_ids(engine.finish_step(output, {request.request_id}))
    assert errors == ({request.request_id} if fault else set())
    if fault:
        bad = [0, 1] if fault == "other_prefix" else [1]
        store_client.remove.assert_called_once_with(
            [(0, request.block_hashes[i]) for i in bad]
        )
    else:
        store_client.remove.assert_not_called()


@_NEEDS_TRITON
def test_requests_without_pd_params_are_not_checksummed():
    """Only requests with do_remote_decode (producers) or do_remote_prefill
    (consumers) in their kv_transfer_params are checksummed."""
    producer = _Engine("kv_producer")
    request = create_request(1, NUM_TOKENS)
    producer.scheduler.add_request(request)
    for _ in range(NUM_TOKENS):
        output = producer.schedule()
        assert output.kv_checksum_scheduled is None
        if request.num_computed_tokens >= request.num_prompt_tokens:
            break
        producer.finish_step(output)
    else:
        raise AssertionError("the prefill never finished")
