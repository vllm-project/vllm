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
from vllm.distributed.kv_transfer.kv_checksum.kernels import DCPLayout
from vllm.distributed.kv_transfer.kv_checksum.scheduler import (
    KV_TRANSFER_PARAMS_KEY,
    KVChecksumPayload,
    KVChecksumScheduler,
    _chunk_sums,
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
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    MambaManager,
)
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
            max_dcp_size=1,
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
@pytest.mark.parametrize(
    ("sent_value", "expected_bad"),
    [(33, []), (99, [0, 1])],
    ids=["match", "mismatch"],
)
def test_compare_group_handles_huge_producer_block_size(sent_value, expected_bad):
    """A producer payload advertising a huge block_size must not trigger an
    unbounded np.pad allocation in _chunk_sums or an O(blocks_per_chunk)
    mismatch scan in _compare_group."""
    sched = _cpu_scheduler(_kv_cache_config(HEADS, LAYERS))
    huge_block_size = BLOCK_SIZE * (1 << 50)
    num_tokens = BLOCK_SIZE + 3
    group_checksum = KVChecksumGroup(
        start=0,
        replica_keys=[(1, 0)],
        values=np.array([[11], [22]], dtype=np.uint64),
    )
    record = KVChecksumRecord(
        rank=(0, 0, 0),
        fingerprints={0: 999},
        skipped_groups=frozenset(),
        checksums={"req": {0: group_checksum}},
    )
    payload = KVChecksumPayload(
        tp_size=1,
        num_tokens=num_tokens,
        groups={
            0: (
                999,
                huge_block_size,
                0,
                np.array([sent_value], dtype=np.uint64),
            )
        },
    )
    expected = KVChecksumPayload.from_bytes(payload.to_bytes())
    pending = _Pending(
        blocks=KVChecksumBlocks(num_tokens=num_tokens, groups={0: (0, [1, 2])}),
        expected=expected,
        reports={record.rank: ({0: group_checksum}, record)},
    )
    assert sched._compare_group(pending, expected, 0, skipped=False) == expected_bad


def _compare_load(
    config: KVCacheConfig,
    sent: int,
    loaded: int,
    sent_group: tuple[int, int, list[int]],
    values: list[int],
) -> tuple[dict[int, list[int]], list[str]]:
    """Compare a load of `loaded` tokens whose blocks sum to `values` with the
    block size, start and sums P sent after `sent` tokens. Returns the
    mismatching block positions and why the group could not be compared."""
    scheduler = _cpu_scheduler(config)
    blocks = scheduler._blocks(
        KVCacheBlocks(([KVCacheBlock(block_id=i + 1) for i in range(len(values))],)),
        0,
        loaded,
        sent,
    )
    checksums = {
        0: KVChecksumGroup(
            start=blocks.groups[0][0],
            replica_keys=[(1, 0)],
            values=np.array(values, dtype=np.uint64)[:, None],
        )
    }
    record = KVChecksumRecord(
        rank=(0, 0, 0),
        fingerprints={0: 999},
        skipped_groups=frozenset(),
        checksums={"req": checksums},
    )
    block_size, start, sent_values = sent_group
    sums = np.array(sent_values, dtype=np.uint64)
    pending = _Pending(
        blocks=blocks,
        expected=KVChecksumPayload(1, sent, {0: (999, block_size, start, sums)}),
        reports={record.rank: (checksums, record)},
    )
    mismatches, unverified = scheduler._compare(pending)
    return mismatches, [e.reason for e in unverified]


def _ring_config(block_size: int) -> KVCacheConfig:
    spec = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
    )
    config = _kv_cache_config(HEADS, LAYERS)
    config.kv_cache_groups = [
        make_kv_cache_group(
            LAYERS, spec, manager_config=CircularBufferManager.config(compress_ratio=4)
        )
    ]
    return config


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("p_ring", "d_ring", "sent_start"), [(8, 16, 207), (16, 8, 103)]
)
def test_ring_capacity_mismatch_is_reported_unit(p_ring, d_ring, sent_start):
    """Also when D's last turn starts in the middle of P's larger one."""
    assert _compare_load(
        _ring_config(d_ring), 1661, 1661, (p_ring, sent_start, [123]), [123]
    ) == ({}, ["ring capacities differ"])


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("sent", "loaded", "sent_start", "sent_values", "reason"),
    [
        # The extra block would hide that D's open group is in turn 207.
        (1665, 1663, 207, [555, 123], "invalid ring checksum span"),
        (0, 5, 0, [123], "producer checksums do not cover all loaded blocks"),
    ],
)
def test_ring_payload_fails_closed_unit(sent, loaded, sent_start, sent_values, reason):
    assert _compare_load(
        _ring_config(8), sent, loaded, (8, sent_start, sent_values), [123]
    ) == ({}, [reason])


@pytest.mark.cpu_test
@pytest.mark.parametrize("last_sum", [6, 99])
@pytest.mark.parametrize(("sent", "loaded"), [(321, 322), (322, 321)])
def test_partial_last_block_fails_closed_unit(sent, loaded, last_sum):
    """With other MTP depths on P and D, the last block can hold other tokens.
    The five full blocks before it match, but do not verify the load."""
    assert _compare_load(
        _kv_cache_config(HEADS, LAYERS, block_size=64),
        sent,
        loaded,
        (64, 0, [1, 2, 3, 4, 5, last_sum]),
        [1, 2, 3, 4, 5, 6],
    ) == ({}, ["producer checksums do not cover all loaded blocks"])


@pytest.mark.cpu_test
@pytest.mark.parametrize("compress_ratio", [0, -1])
def test_ring_rejects_non_positive_compress_ratio(compress_ratio):
    with pytest.raises(ValueError, match="compress_ratio must be positive"):
        CircularBufferManager.config(compress_ratio=compress_ratio)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("values", "start", "block_size", "chunk_size", "num_tokens", "expected"),
    [
        # Empty input.
        ([], 0, 4, 16, 0, (0, [])),
        # Partial tail past end of tokens is summed without padding.
        ([10, 20, 30, 40, 50], 0, 4, 16, 18, (0, [100, 50])),
        # Partial tail before end of tokens is excluded.
        ([10, 20, 30, 40, 50], 0, 4, 16, 25, (0, [100])),
        # Leading unaligned blocks are skipped; trailing partial chunk included.
        ([1, 2, 3, 4, 5], 2, 4, 16, 28, (1, [12])),
        # Offset past len(values) returns empty without padding or reshaping.
        ([7], 1, 4, 4 * (1 << 50), 8, (1, [])),
        # No complete chunk and no padding needed. Avoid reshaping
        # an empty array with an excessively large dimension.
        ([7], 0, 4, 4 * (1 << 60), 16, (0, [])),
        # Huge chunk_size with partial tail allocates O(len(values)).
        ([11, 22], 0, 4, 4 * (1 << 50), 7, (0, [33])),
        # uint64 modular wraparound across blocks in a chunk and in a tail.
        ([(1 << 64) - 1, 5, (1 << 64) - 2, 3], 0, 4, 8, 16, (0, [4, 1])),
        ([(1 << 64) - 1, 5], 0, 4, 16, 8, (0, [4])),
    ],
)
def test_chunk_sums_edge_cases(
    values, start, block_size, chunk_size, num_tokens, expected
):
    first, sums = _chunk_sums(
        np.array(values, dtype=np.uint64), start, block_size, chunk_size, num_tokens
    )
    assert first == expected[0]
    assert sums.dtype == np.uint64
    np.testing.assert_array_equal(sums, np.array(expected[1], dtype=np.uint64))


@pytest.mark.cpu_test
@pytest.mark.parametrize("prefix", [0, 16])
@pytest.mark.parametrize(
    ("compress_ratio", "end", "position", "num_tokens"),
    [
        # Turns end on a compression group boundary: only the last one counts.
        (4, 5, 0, 5),
        (4, 21, 2, 21),
        (4, 24, 2, 24),
        (4, 25, 3, 25),
        # The open group can span two turns: every written row.
        (3, 5, 0, 5),
        (3, 17, 0, 17),
        # Rows are not tokens: the whole page.
        (None, 5, 0, 8),
        (None, 21, 0, 8),
    ],
)
def test_ring_checksums_cover_the_rows_still_read(
    prefix, compress_ratio, end, position, num_tokens
):
    """A ring's one page is checksummed even after a local prefix hit."""
    config = _kv_cache_config(HEADS, LAYERS)
    ring = AttentionSpec(
        block_size=8, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
    )
    config.kv_cache_groups.append(
        make_kv_cache_group(
            [EXTRA_LAYER],
            ring,
            manager_config=CircularBufferManager.config(compress_ratio=compress_ratio),
        )
    )
    paged = [KVCacheBlock(block_id=1), KVCacheBlock(block_id=2)]
    blocks = KVCacheBlocks((paged, [KVCacheBlock(block_id=3)]))
    selected = _cpu_scheduler(config)._blocks(blocks, min(prefix, end), end)
    assert selected.groups[1] == (position, [3])
    assert selected.ring_num_tokens == {1: num_tokens}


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
@pytest.mark.parametrize("early_checksums", [False, True])
def test_loads_reported_failed_are_not_verified(early_checksums):
    """A load the connector reports failed, by request or by its blocks, is
    not verified even if its checksums arrived before the failure."""
    sched = _cpu_scheduler(_kv_cache_config(HEADS, LAYERS))
    for req_id, block_ids in (
        ("invalid", [1, 2]),
        ("control", [3, 4]),
        ("failed", [5, 6]),
    ):
        sched._recvs[req_id] = _Pending(
            KVChecksumBlocks(num_tokens=2 * BLOCK_SIZE, groups={0: (0, block_ids)})
        )
    values = np.array([11, 22], dtype=np.uint64)
    if early_checksums:
        payload = KVChecksumPayload(
            tp_size=1,
            num_tokens=2 * BLOCK_SIZE,
            groups={0: (999, BLOCK_SIZE, 0, values)},
        ).to_bytes()
        early = KVChecksumRecord(
            rank=(0, 0, 0),
            checksums={},
            skipped_groups=frozenset(),
            fingerprints={0: 999},
            received=dict.fromkeys(("invalid", "control", "failed"), payload),
        )
        output = KVConnectorOutput(kv_checksums=[early])
        sched.update_from_output(output)
        assert not output.failed_recving

    output = KVConnectorOutput(invalid_block_ids={2}, failed_recving={"failed"})
    sched.update_from_output(output)
    assert output.failed_recving == {"failed"}
    assert output.invalid_block_ids == {2}

    # Only the control has a local checksum, so it needs the early report to
    # verify. Verifying either failed load would add it to failed_recving.
    local = KVChecksumRecord(
        rank=(0, 0, 0),
        checksums={"control": {0: KVChecksumGroup(0, [(1, 0)], values[:, None])}},
        skipped_groups=frozenset(),
        fingerprints={0: 999},
    )
    output = KVConnectorOutput(
        finished_recving={"invalid", "control", "failed"}, kv_checksums=[local]
    )
    sched.update_from_output(output)
    assert output.failed_recving == (set() if early_checksums else {"control"})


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
