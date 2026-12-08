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

import numpy as np
import pybase64 as base64
import pytest
import torch

from vllm.distributed.kv_transfer.kv_checksum.checksum import (
    KVChecksumBlocks,
    KVChecksumGroup,
    KVChecksumRecord,
    kv_checksum_platform_supported,
)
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
# A Mamba layer, standing in for hybrid models where Mamba groups are skipped.
MAMBA_LAYER = "model.layers.3.linear_attn"
MAMBA_SPEC = MambaSpec(
    block_size=BLOCK_SIZE,
    shapes=((4, 8), (2, 8)),
    dtypes=(torch.bfloat16, torch.float32),
    mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
)


def _kv_cache_config(
    heads: int,
    layers: list[str],
    extra_group: bool = False,
    mamba_spec: MambaSpec | None = None,
    block_size: int = BLOCK_SIZE,
) -> KVCacheConfig:
    spec = AttentionSpec(
        block_size=block_size, num_kv_heads=heads, head_size=8, dtype=torch.bfloat16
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
        hash_block_size=block_size,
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
        mamba: bool = False,
        block_size: int = BLOCK_SIZE,
        checksum: bool = True,
    ):
        """`extra_group`: None, or whether the workers can checksum a second
        group ("covered"), skip it for lack of a cache ("skipped"), or leave
        it out as it holds a drafter layer ("draft").
        `mamba`: add a Mamba group, as hybrid models have."""
        vllm_config = create_vllm_config(
            kv_connector=connector,
            kv_role=kv_role,
            block_size=block_size,
            kv_load_failure_policy=policy,
        )
        kv_transfer_config = vllm_config.kv_transfer_config
        assert kv_transfer_config is not None
        kv_transfer_config.enable_kv_checksum = checksum
        vllm_config.parallel_config.tensor_parallel_size = tp_size
        vllm_config.parallel_config.pipeline_parallel_size = pp_size
        if mamba:
            vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
        stages = [LAYERS[i::pp_size] for i in range(pp_size)]
        has_extra = extra_group is not None
        mamba_spec = MAMBA_SPEC if mamba else None
        self.tp_size = tp_size
        # Like the engine's, the scheduler's config is the first worker's.
        self.connector = connector
        scheduler_config = _kv_cache_config(
            HEADS, stages[0], has_extra, mamba_spec, block_size
        )
        self.scheduler = create_scheduler(vllm_config, kv_cache_config=scheduler_config)
        self.block_size = block_size
        # Per layer, [blocks, heads, tokens, cell] bytes; ranks view their heads.
        self.kv = {
            layer: torch.zeros(
                NUM_BLOCKS,
                HEADS,
                block_size,
                CELL_BYTES,
                dtype=torch.uint8,
                device=DEVICE,
            )
            for layer in LAYERS
        }
        replicas = max(1, tp_size // HEADS)
        heads_per_rank = max(1, HEADS // tp_size)
        self.workers = []
        for pp_rank, layers in enumerate(stages):
            for tp_rank in range(tp_size):
                first = tp_rank // replicas * heads_per_rank
                caches = {
                    layer: self.kv[layer][:, first : first + heads_per_rank].view(
                        torch.bfloat16
                    )
                    for layer in layers
                }
                if extra_group in ("covered", "draft"):
                    caches[EXTRA_LAYER] = torch.zeros_like(caches[layers[0]])
                if mamba_spec is not None:
                    caches[MAMBA_LAYER] = torch.zeros(
                        NUM_BLOCKS,
                        1,
                        1,
                        mamba_spec.state_content_size_bytes,
                        dtype=torch.int8,
                        device=DEVICE,
                    )
                self.workers.append(
                    KVChecksumWorker(
                        _kv_cache_config(
                            heads_per_rank, layers, has_extra, mamba_spec, block_size
                        ),
                        caches,
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                        pp_rank=pp_rank,
                        uniform_kv_heads=HEADS,
                        draft_layer_names=frozenset(
                            [EXTRA_LAYER] if extra_group == "draft" else []
                        ),
                    )
                )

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
    gen = torch.Generator().manual_seed(0)
    for kv in producer.kv.values():
        for block_id in block_ids:
            kv[block_id] = torch.randint(
                0, 256, kv[block_id].shape, generator=gen, dtype=torch.uint8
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
    return _Transfer(params, sent, block_ids)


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
    else:
        start, block_ids = _block_ids(output, request.request_id, send=False)
    stale_block = (
        consumer.kv[LAYERS[1]][block_ids[-1]].clone()
        if corrupt == "stale-block"
        else None
    )
    _copy_blocks(producer, consumer, transfer, start, block_ids)
    if stale_block is not None:
        # Emulate NIXL reporting DONE while one descriptor is still queued:
        # this destination block still holds the previous request's KV.
        consumer.kv[LAYERS[1]][block_ids[-1]].copy_(stale_block)
    if corrupt == "kv":
        consumer.kv[LAYERS[1]][block_ids[-1], 0, 0, 0] ^= 1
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


def _cpu_scheduler(
    kv_cache_config: KVCacheConfig,
    *,
    tp_size: int = 1,
    pp_size: int = 1,
    pcp_size: int = 1,
    dcp_size: int = 1,
) -> KVChecksumScheduler:
    vllm_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(enable_kv_checksum=True),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=pp_size,
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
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
        tp_rank=0,
        pp_rank=0,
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
        reports={(0, 0, 0): ({0: group_checksum}, record)},
    )
    with pytest.raises(
        _Unverified, match="producer checksums do not cover all loaded blocks"
    ):
        sched._compare_group(pending, expected, 0, skipped=False)


@pytest.mark.cpu_test
def test_mamba_group_skipped_and_mamba_only_unverified_unit():
    """KVChecksumScheduler._blocks omits Mamba groups while keeping attention
    groups, and a Mamba-only model fails closed as unverified."""
    hybrid_cfg = _kv_cache_config(HEADS, LAYERS, mamba_spec=MAMBA_SPEC)
    hybrid_sched = _cpu_scheduler(hybrid_cfg)
    blocks = KVCacheBlocks(
        blocks=(
            [KVCacheBlock(block_id=1), KVCacheBlock(block_id=2)],
            [KVCacheBlock(block_id=3), KVCacheBlock(block_id=4)],
        )
    )
    checksum_blocks = hybrid_sched._blocks(blocks, 0, 2 * BLOCK_SIZE)
    assert checksum_blocks.groups == {0: (0, [1, 2])}

    mamba_only_cfg = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group([MAMBA_LAYER], MAMBA_SPEC)],
    )
    mamba_only_sched = _cpu_scheduler(mamba_only_cfg)
    mamba_blocks = mamba_only_sched._blocks(
        KVCacheBlocks(blocks=([KVCacheBlock(block_id=1)],)), 0, BLOCK_SIZE
    )
    assert mamba_blocks.groups == {}

    record = KVChecksumRecord(
        tp_rank=0,
        pp_rank=0,
        fingerprints={},
        skipped_groups=frozenset({0}),
        checksums={"req": {}},
    )
    pending = _Pending(
        blocks=mamba_blocks,
        expected=KVChecksumPayload(tp_size=1, num_tokens=BLOCK_SIZE, groups={}),
        reports={(0, 0, 0): ({}, record)},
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
def test_prefix_hit_verifies_only_loaded_blocks():
    """With a local prefix hit the consumer loads, and checks, only the
    blocks after it."""
    producer = _Engine("kv_producer")
    consumer = _Engine("kv_consumer")
    prefix = BLOCK_SIZE
    transfer = _prefill(
        producer,
        create_request(1, NUM_TOKENS, prefix, do_remote_decode=True),
    )

    local = create_request(2, NUM_TOKENS, prefix, max_tokens=1)
    consumer.scheduler.add_request(local)
    consumer.finish_step(consumer.schedule())
    request = create_request(1, NUM_TOKENS, prefix, do_remote_prefill=True)
    request.kv_transfer_params = {**transfer.params, "do_remote_prefill": True}
    consumer.scheduler.add_request(request)
    output = consumer.schedule()
    start, block_ids = _block_ids(output, request.request_id, send=False)
    assert (start, len(block_ids)) == (1, 2)
    _copy_blocks(producer, consumer, transfer, start, block_ids)
    engine_outputs = consumer.finish_step(output, {request.request_id})
    assert not _error_ids(engine_outputs)


@_NEEDS_TRITON
def test_load_starting_inside_a_producer_block_is_unverified():
    """A consumer with smaller blocks whose local prefix hit ends inside a
    producer block cannot compare its first loaded block, so the load is
    unverified rather than verified without it."""
    producer = _Engine("kv_producer", "NixlPushConnector", block_size=32)
    consumer = _Engine("kv_consumer", "NixlPushConnector", block_size=16)
    prefix = 16
    transfer = _prefill(
        producer, create_request(1, NUM_TOKENS, prefix, do_remote_decode=True)
    )

    local = create_request(2, NUM_TOKENS, prefix, max_tokens=1)
    consumer.scheduler.add_request(local)
    consumer.finish_step(consumer.schedule())
    request = create_request(1, NUM_TOKENS, prefix, do_remote_prefill=True)
    request.kv_transfer_params = {**transfer.params, "do_remote_prefill": True}
    consumer.scheduler.add_request(request)
    output = consumer.schedule()
    start, block_ids = _block_ids(output, request.request_id, send=False)
    assert start == 1 and transfer.sent is not None
    _copy_blocks(producer, consumer, transfer, start, block_ids)
    engine_outputs = consumer.finish_step(
        output, {request.request_id}, {request.request_id: transfer.sent}
    )
    assert _error_ids(engine_outputs) == {request.request_id}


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
@pytest.mark.parametrize("corrupt", [None, "kv"])
def test_hybrid_model_skips_mamba_and_verifies_attention(connector, corrupt):
    """In a hybrid model, Mamba groups are skipped while attention KV groups
    are still verified: a correct load passes and corrupted KV fails."""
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


@_NEEDS_TRITON
@pytest.mark.parametrize(
    "producer_cfg, consumer_cfg",
    [
        # TP=2 DCP=2 producer -> TP=1 DCP=1 consumer (different virtual block sizes)
        ((1, 2, 2, 1), (1, 1, 1, 1)),
        # TP=1 PCP=2 DCP=2 producer -> TP=2 DCP=2 consumer (interleave=4)
        ((2, 1, 2, 4), (1, 2, 2, 4)),
        # Replicated PCP=2 TP=2 DCP=1 producer -> TP=1 DCP=1 consumer
        ((2, 2, 1, 1), (1, 1, 1, 1)),
        # TP=1 DCP=1 producer -> TP=2 DCP=2 consumer (smaller producer block size)
        ((1, 1, 1, 1), (1, 2, 2, 2)),
    ],
    ids=["dcp-to-plain", "pcp-dcp-to-dcp", "replicated-pcp-to-plain", "plain-to-dcp"],
)
@pytest.mark.parametrize("corrupt", [False, True])
def test_pcp_and_dcp_schedulers_verify_across_topologies(
    producer_cfg, consumer_cfg, corrupt
):
    """Producers and consumers running different PCP/DCP/TP topologies agree
    on logical block checksums and fail on a single-bit tamper."""
    p_pcp, p_tp, p_dcp, p_interleave = producer_cfg
    c_pcp, c_tp, c_dcp, c_interleave = consumer_cfg
    mla_spec = MLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=16,
        head_size_v=0,
        dtype=torch.bfloat16,
        max_tp_shards=1,
        dcp_sharded=True,
    )
    num_tokens = 80  # Spans multiple virtual blocks for both dcp=1 and dcp=2.
    gen = torch.Generator().manual_seed(71)
    # Full logical KV per layer: [num_tokens, 1, 32 bytes]
    full_kv = {
        layer: torch.randint(
            0, 256, (num_tokens, 1, CELL_BYTES), generator=gen, dtype=torch.uint8
        )
        for layer in LAYERS
    }

    def run_side(
        role: str,
        pcp_size: int,
        tp_size: int,
        dcp_size: int,
        interleave: int,
        expected_bytes: bytes | None = None,
        tamper: bool = False,
    ):
        kv_cfg = KVCacheConfig(
            num_blocks=NUM_BLOCKS,
            kv_cache_tensors=[],
            kv_cache_groups=[make_kv_cache_group(LAYERS, mla_spec)],
            hash_block_size=BLOCK_SIZE,
        )
        sched = _cpu_scheduler(
            kv_cfg, tp_size=tp_size, pcp_size=pcp_size, dcp_size=dcp_size
        )
        virtual_bs = BLOCK_SIZE * dcp_size
        n_blocks = (num_tokens + virtual_bs - 1) // virtual_bs
        block_ids = list(range(1, n_blocks + 1))
        kv_blocks = KVCacheBlocks(([KVCacheBlock(bid) for bid in block_ids],))
        sched._kv_cache_manager = SimpleNamespace(
            kv_cache_config=kv_cfg, get_blocks=lambda _: kv_blocks
        )  # type: ignore[assignment]
        req = create_request(1, num_tokens)
        if role == "producer":
            req.kv_transfer_params = {"do_remote_decode": True}
            sched_out = SimpleNamespace(
                num_scheduled_tokens={req.request_id: num_tokens},
                kv_checksum_scheduled=None,
                kv_checksums_to_send={},
            )
            sched.on_scheduled(sched_out, {req.request_id: req})  # type: ignore[arg-type]
        else:
            req.num_computed_tokens = num_tokens
            req.kv_transfer_params = {"do_remote_prefill": True}
            sched._connector = SimpleNamespace(
                get_external_cache_hit_sources=lambda r, n: {CacheHitSource.P2P: n}
            )  # type: ignore[assignment]
            sched.add_recv(req, num_tokens, num_tokens)
            sched_out = SimpleNamespace(
                num_scheduled_tokens={},
                kv_checksum_scheduled=None,
                kv_checksums_to_send={},
            )
            sched.on_scheduled(sched_out, {})  # type: ignore[arg-type]

        scheduled = sched_out.kv_checksum_scheduled
        assert scheduled is not None
        records = []
        # Match parallel_state._DCP ordering: TP outer, PCP inner.
        rank_grid = [(pcp, tp) for tp in range(tp_size) for pcp in range(pcp_size)]
        for idx, (pcp_rank, tp_rank) in enumerate(rank_grid):
            dcp_rank = idx % dcp_size if dcp_size > 1 else 0
            caches = {}
            for layer in LAYERS:
                buf = torch.zeros(
                    NUM_BLOCKS,
                    1,
                    BLOCK_SIZE,
                    CELL_BYTES,
                    dtype=torch.uint8,
                    device=DEVICE,
                )
                for b_pos, bid in enumerate(block_ids):
                    for local_t in range(BLOCK_SIZE):
                        if dcp_size == 1:
                            t_off = local_t
                        else:
                            t_off = (
                                (local_t // interleave) * (dcp_size * interleave)
                                + dcp_rank * interleave
                                + (local_t % interleave)
                            )
                        global_t = b_pos * virtual_bs + t_off
                        if global_t < num_tokens:
                            buf[bid, 0, local_t] = full_kv[layer][global_t, 0].to(
                                DEVICE
                            )
                if tamper and idx == len(rank_grid) - 1 and layer == LAYERS[-1]:
                    buf[block_ids[0], 0, 0, 0] ^= 1
                caches[layer] = buf.view(torch.bfloat16)
            worker = KVChecksumWorker(
                kv_cfg,
                caches,
                tp_rank=tp_rank,
                tp_size=tp_size,
                pp_rank=0,
                uniform_kv_heads=1,
                pcp_rank=pcp_rank,
                pcp_size=pcp_size,
                dcp_rank=dcp_rank,
                dcp_size=dcp_size,
                cp_interleave=interleave,
            )
            worker.bind(scheduled)
            res = KVConnectorTransferResults(
                finished_recving={req.request_id} if role == "consumer" else set(),
                kv_checksums={req.request_id: expected_bytes}
                if expected_bytes is not None
                else {},
            )
            pending = worker.post_forward(res, set())
            assert pending is not None
            record = pending.enqueue_async_cpu_copy()
            if torch.accelerator.is_available():
                torch.accelerator.synchronize()
            records.append(record)

        kv_out = KVConnectorOutput(
            finished_recving={req.request_id} if role == "consumer" else None,
            kv_checksums=records,
        )
        sched.update_from_output(kv_out)
        if role == "producer":
            req.status = RequestStatus.FINISHED_LENGTH_CAPPED
            params: dict[str, Any] = {}
            sched.request_finished(req, params)
            next_out = SimpleNamespace(
                num_scheduled_tokens={},
                kv_checksum_scheduled=None,
                kv_checksums_to_send={},
            )
            sched.on_scheduled(next_out, {})  # type: ignore[arg-type]
            return next_out.kv_checksums_to_send[req.request_id], req.request_id
        return kv_out.failed_recving, req.request_id

    payload_bytes, _ = run_side("producer", p_pcp, p_tp, p_dcp, p_interleave)
    failed, req_id = run_side(
        "consumer",
        c_pcp,
        c_tp,
        c_dcp,
        c_interleave,
        expected_bytes=payload_bytes,
        tamper=corrupt,
    )
    assert failed == ({req_id} if corrupt else set())
