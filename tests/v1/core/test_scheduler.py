# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import dataclasses
import random
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from transformers import OPTConfig

from tests.v1.kv_connector.unit.utils import (
    MockKVConnectorMetadata,
    assert_kv_cache_empty,
)
from vllm.config import (
    CacheConfig,
    ECTransferConfig,
    KVTransferConfig,
    LoRAConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.config.watermarking import WatermarkConfig
from vllm.distributed.aux_output_connector.connector import (
    AuxRequestOutput,
    InlineAuxOutputSchedulerConnector,
    retained_objects,
)
from vllm.distributed.ec_transfer import (
    ensure_ec_transfer_initialized,
    ensure_ec_transfer_shutdown,
    get_ec_transfer,
)
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
    ECCPUConnectorMetadata,
    ECCPUWorkerMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.connector import ECCPUConnector
from vllm.distributed.ec_transfer.ec_connector.example.connector import (
    ECExampleConnector,
    ECExampleConnectorMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.metrics import ECConnectorStats
from vllm.distributed.ec_transfer.ec_connector.utils import PlaceholderMetadataResolver
from vllm.distributed.ec_transfer.ec_events import AllECCleared, ECStored
from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import (
    ExampleConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnector,
    HiSparseConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.outputs import RequestError
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.utils.hashing import sha256
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.diffusion_scheduler import (
    DiffusionAsyncScheduler,
    DiffusionScheduler,
    diffusion_canvas_width,
)
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    CrossAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.engine import CheckpointState, FinishReason
from vllm.v1.engine.core import EngineCore
from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.metrics.iteration_workload import (
    QueuedWorkload,
    ScheduledWorkload,
)
from vllm.v1.metrics.spec_decode import SpecDecodeOutputStats
from vllm.v1.metrics.stats import SchedulerIterationDetails
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    DraftTokenIds,
    ECConnectorOutput,
    KVConnectorOutput,
    LogprobsLists,
    LogprobsTensors,
    ModelRunnerOutput,
    SamplingMaskLists,
    make_empty_encoder_model_runner_output,
)
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputGrammar, StructuredOutputManager
from vllm.v1.worker.gpu.ec_connector import ActiveECConnector

from .utils import (
    EOS_TOKEN_ID,
    create_requests,
    create_scheduler,
    mock_kv,
    new_kv_cache_group,
    new_sliding_window_layer,
)

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    ("async_scheduling", "outcome", "num_speculative_tokens"),
    [
        (False, outcome, 3)
        for outcome in ("accepted", "rejected", "finished", "preempted", "stale")
    ]
    + [(True, "accepted", 3), (False, "accepted", 0), (False, "finished", 0)],
)
def test_mamba_decode_checkpoint_publication(
    async_scheduling: bool, outcome: str, num_speculative_tokens: int
):
    """Publish accepted checkpoints before retirement; never publish rejected work."""
    block_size = 16
    scheduler = create_scheduler(
        model="Qwen/Qwen3-0.6B",
        enable_prefix_caching=True,
        async_scheduling=async_scheduling,
        num_speculative_tokens=num_speculative_tokens or None,
        speculative_method="ngram_gpu",
        block_size=block_size,
        kv_cache_layer_config=MambaManager.layer_config(
            MambaSpec(block_size=block_size, shapes=((1, 1),), dtypes=(torch.float32,)),
            enable_prefix_caching=True,
            num_speculative_blocks=int(num_speculative_tokens > 0),
        ),
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=block_size - (2 if num_speculative_tokens else 1),
        block_size=block_size,
        max_tokens=2 + num_speculative_tokens if outcome == "finished" else 32,
    )
    scheduler.add_request(request)
    prefill = scheduler.schedule()
    scheduler.update_from_output(
        prefill,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[0]],
        ),
    )
    draft_tokens = list(range(1, num_speculative_tokens + 1))
    scheduler.update_draft_token_ids(
        DraftTokenIds([request.request_id], [draft_tokens])
    )
    decode = scheduler.schedule()
    assert decode.num_scheduled_tokens[request.request_id] == 1 + num_speculative_tokens
    assert len(decode.scheduled_spec_decode_tokens.get(request.request_id, [])) == (
        num_speculative_tokens
    )
    if outcome in ("preempted", "stale"):
        assert scheduler.reset_prefix_cache(reset_running_requests=True)
        assert request.status == RequestStatus.PREEMPTED
        assert request.num_stale_output_tokens == 4
        if outcome == "stale":
            # Resume before the old decode completes; its output must stay uncached.
            assert scheduler.schedule().num_scheduled_tokens[request.request_id] > 0
            assert request.status == RequestStatus.RUNNING
    accepted = 1 if outcome == "rejected" else 1 + num_speculative_tokens
    scheduler.update_from_output(
        decode,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[list(range(1, accepted + 1))],
        ),
    )
    if outcome == "accepted":
        # The next allocation retires the checkpoint from the request's table.
        scheduler.update_draft_token_ids(
            DraftTokenIds([request.request_id], [draft_tokens])
        )
        assert scheduler.schedule().num_scheduled_tokens[request.request_id] == (
            1 + num_speculative_tokens
        )
    elif outcome == "finished":
        assert request.is_finished()
    elif outcome in ("preempted", "stale"):
        if outcome == "preempted":
            assert request.num_computed_tokens == 0
        assert request.num_output_tokens == 1
        assert request.num_stale_output_tokens == 0
    else:
        assert request.num_computed_tokens == block_size - 1
    probe = Request(
        request_id="probe",
        prompt_token_ids=list(request.all_token_ids),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )
    _, cached_tokens, _ = scheduler.kv_cache_manager.get_computed_blocks(probe)
    assert cached_tokens == (block_size if outcome in ("accepted", "finished") else 0)


def test_scheduled_encoder_input_stats_output_embeddings():
    scheduler = create_scheduler()
    scheduler.observability_config.enable_logging_iteration_details = True
    scheduler.max_num_encoder_input_tokens = 441
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=441)
    mm_features = [
        MultiModalFeatureSpec(
            data=MultiModalKwargsItem.dummy(),
            modality="image",
            identifier="image-0",
            mm_position=PlaceholderRange(offset=0, length=196),
        ),
        MultiModalFeatureSpec(
            data=MultiModalKwargsItem.dummy(),
            modality="video",
            identifier="video-0",
            mm_position=PlaceholderRange(offset=200, length=196),
        ),
        MultiModalFeatureSpec(
            data=MultiModalKwargsItem.dummy(),
            modality="audio",
            identifier="audio-0",
            mm_position=PlaceholderRange(offset=400, length=49),
        ),
    ]
    (request,) = create_requests(num_requests=1, num_tokens=449)
    request.mm_features = mm_features
    scheduler.add_request(request)

    stats = scheduler.schedule().iteration_details

    assert stats is not None
    assert stats.num_encoder_inputs == 3
    assert stats.num_encoder_output_tokens == 441


def test_scheduled_encoder_input_stats_disabled_without_iteration_logging(
    monkeypatch: pytest.MonkeyPatch,
):
    scheduler = create_scheduler()
    make_stats = Mock(side_effect=AssertionError("stats should not be computed"))
    monkeypatch.setattr("vllm.v1.core.sched.scheduler.IterationDetails", make_stats)

    scheduler_output = scheduler.schedule()

    make_stats.assert_not_called()
    assert scheduler_output.iteration_details is None


def test_scheduled_encoder_input_stats_disabled_without_log_stats(
    monkeypatch: pytest.MonkeyPatch,
):
    scheduler = create_scheduler()
    scheduler.collect_stats = False
    scheduler.observability_config.enable_logging_iteration_details = True
    make_stats = Mock(side_effect=AssertionError("stats should not be computed"))
    monkeypatch.setattr("vllm.v1.core.sched.scheduler.IterationDetails", make_stats)

    scheduler_output = scheduler.schedule()

    make_stats.assert_not_called()
    assert scheduler_output.iteration_details is None


def test_iteration_details_count_recomputation_as_prefill():
    scheduler = create_scheduler(
        max_num_seqs=1,
        max_num_batched_tokens=8,
        max_model_len=128,
    )
    scheduler.observability_config.enable_logging_iteration_details = True
    # Keep this test's prefill-to-decode setup self-contained.
    (request,) = create_requests(num_requests=1, num_tokens=8, max_tokens=100)
    scheduler.add_request(request)
    output = scheduler.schedule()
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[0]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    assert request.status == RequestStatus.RUNNING
    assert request.num_output_tokens == 1
    assert scheduler.running == [request]

    scheduler.running.remove(request)
    scheduler._preempt_request(request, 0.0)

    for num_tokens in (8, 1):
        output = scheduler.schedule()
        details = output.iteration_details
        assert details is not None
        assert details.num_prefill_requests == 1
        assert details.num_prefill_tokens == num_tokens
        assert details.num_decode_requests == details.num_decode_tokens == 0
        scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=[request.request_id],
                sampled_token_ids=[[] if num_tokens == 8 else [0]],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )

    details = scheduler.schedule().iteration_details
    assert details is not None
    assert details.num_decode_requests == details.num_decode_tokens == 1
    assert details.num_prefill_requests == details.num_prefill_tokens == 0


def test_iteration_workload_of_chunked_prefills():
    scheduler = create_scheduler(
        max_num_seqs=2,
        max_model_len=32,
        max_num_batched_tokens=4,
        long_prefill_token_threshold=3,
        enable_logging_iteration_details=True,
    )
    requests = create_requests(num_requests=2, num_tokens=8)
    for request in requests:
        scheduler.add_request(request)

    # Each step computes 3 tokens of the first request and 1 of the second, so
    # the prefill lengths are 1.5 and 0.5 tokens, then 4.5 and 1.5.
    for kv_tokens, variance in [(0, 0.25), (4, 2.25)]:
        output = scheduler.schedule()
        details = output.iteration_details
        assert details is not None
        assert (details.num_prefill_requests, details.num_prefill_tokens) == (2, 4)
        assert details.scheduled_workload == ScheduledWorkload(
            sum_prefill_kv_tokens=kv_tokens, var_prefill_length=variance
        )
        scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=[request.request_id for request in requests],
                sampled_token_ids=[[], []],
            ),
        )


def test_iteration_workload_of_decodes_and_waiting_requests():
    scheduler = create_scheduler(
        max_num_seqs=2, max_model_len=128, enable_logging_iteration_details=True
    )
    short, long, waiting = (
        create_requests(
            num_requests=1, num_tokens=num_tokens, max_tokens=100, req_ids=[req_id]
        )[0]
        for req_id, num_tokens in (("short", 8), ("long", 12), ("waiting", 20))
    )
    for request in (short, long, waiting):
        scheduler.add_request(request)

    def step():
        output = scheduler.schedule()
        outputs = scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=[short.request_id, long.request_id],
                sampled_token_ids=[[0], [0]],
            ),
        )
        assert output.iteration_details is not None
        return output.iteration_details.scheduled_workload, outputs[0].scheduler_stats

    # Two prefills of 8 and 12 tokens without context: lengths 4 and 6.
    workload, stats = step()
    assert workload == ScheduledWorkload(var_prefill_length=1.0)
    still_waiting = QueuedWorkload(num_prefill_requests=1, sum_prefill_tokens=20)
    assert stats.queued_workload == still_waiting

    workload, stats = step()
    assert workload == ScheduledWorkload(
        sum_decode_kv_tokens=20, var_decode_kv_tokens=4.0
    )
    assert stats.queued_workload == still_waiting

    # The queue is summarized when the stats are made, whatever ran before.
    # Preemption frees a request's KV, so it has no computed tokens left.
    scheduler.running.remove(long)
    scheduler._preempt_request(long, 0.0)
    stats = scheduler.make_stats()
    assert stats is not None
    assert stats.queued_workload == QueuedWorkload(
        num_prefill_requests=1, sum_prefill_tokens=20, num_decode_requests=1
    )


@pytest.mark.parametrize("policy", ["fcfs", "priority"])
def test_queued_workload_covers_every_waiting_queue(policy):
    scheduler = create_scheduler(
        scheduling_policy=policy, enable_logging_iteration_details=True
    )
    states = [
        (RequestStatus.WAITING, 0),
        (RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR, 0),
        (RequestStatus.WAITING, 32),
        (RequestStatus.PREEMPTED, 70),
        (RequestStatus.WAITING_FOR_REMOTE_KVS, 80),
        (RequestStatus.WAITING_FOR_STREAMING_REQ, 96),
    ]
    requests = create_requests(num_requests=len(states), num_tokens=100)
    (parked,) = create_requests(num_requests=1, num_tokens=40, req_ids=["parked"])
    for request, (status, num_computed_tokens) in zip(requests, states):
        request.status = status
        request.num_computed_tokens = num_computed_tokens
        scheduler.add_request(request)
    scheduler.async_kv_waiting.add_request(parked)
    assert scheduler.kv_holding_waiting and len(scheduler.deferred_waiting) == 3

    stats = scheduler.make_stats()

    assert stats is not None
    assert stats.num_waiting_reqs + stats.num_skipped_waiting_reqs == 7
    assert stats.queued_workload == QueuedWorkload(
        num_prefill_requests=5,
        sum_prefill_tokens=440,
        var_prefill_length=576.0,
        num_decode_requests=2,
        sum_decode_kv_tokens=150,
        var_decode_kv_tokens=25.0,
    )


def _queued_workload(scheduler: Scheduler) -> QueuedWorkload:
    stats = scheduler.make_stats()
    assert stats is not None and stats.queued_workload is not None
    return stats.queued_workload


def _scan_queued_workload(scheduler: Scheduler) -> QueuedWorkload:
    """What the tally of the waiting queues must equal at any time."""
    lengths: tuple[list[int], list[int]] = ([], [])
    for queue in (
        scheduler.waiting,
        scheduler.kv_holding_waiting,
        scheduler.async_kv_waiting,
    ):
        for request in queue:
            if request.status in (
                RequestStatus.PREEMPTED,
                RequestStatus.WAITING_FOR_REMOTE_KVS,
            ):
                lengths[1].append(request.num_computed_tokens)
            else:
                lengths[0].append(request.num_tokens)
    prefill, decode = lengths
    return QueuedWorkload(
        num_prefill_requests=len(prefill),
        sum_prefill_tokens=sum(prefill),
        var_prefill_length=float(np.var(prefill)) if prefill else 0.0,
        num_decode_requests=len(decode),
        sum_decode_kv_tokens=sum(decode),
        var_decode_kv_tokens=float(np.var(decode)) if decode else 0.0,
    )


def test_queued_workload_follows_a_streaming_session_update():
    """The next input of a waiting streaming session changes its length."""
    scheduler = create_scheduler(enable_logging_iteration_details=True)

    def session_input(num_tokens: int) -> Request:
        (request,) = create_requests(
            num_requests=1, num_tokens=num_tokens, max_tokens=1, req_ids=["session"]
        )
        request.resumable = True
        return request

    scheduler.add_request(session_input(8))
    scheduler.update_from_output(
        scheduler.schedule(),
        ModelRunnerOutput(req_ids=["session"], sampled_token_ids=[[0]]),
    )
    # The session waits with its 8 prompt tokens and the sampled one.
    assert _queued_workload(scheduler) == QueuedWorkload(
        num_prefill_requests=1, sum_prefill_tokens=9
    )

    # The next input replaces the sampled token.
    scheduler.add_request(session_input(4))

    assert _queued_workload(scheduler) == QueuedWorkload(
        num_prefill_requests=1, sum_prefill_tokens=12
    )


def test_add_requests():
    scheduler = create_scheduler()
    requests = create_requests(num_requests=10)

    for i, request in enumerate(requests):
        scheduler.add_request(request)
        assert request.request_id in scheduler.requests
        assert len(scheduler.waiting) == i + 1


def _aux_output_connector(scheduler: Scheduler) -> InlineAuxOutputSchedulerConnector:
    manager = scheduler.kv_cache_manager
    return InlineAuxOutputSchedulerConnector(
        manager, retained_objects(scheduler.vllm_config, manager.kv_cache_config)[0]
    )


@pytest.mark.parametrize("max_tokens", [1, 2])
def test_routed_experts_prompt_start_at_prompt_end(max_tokens):
    """A prompt-end offset should return empty routing data, not crash."""
    scheduler = create_scheduler()
    (request,) = create_requests(num_requests=1, max_tokens=max_tokens)
    assert request.sampling_params is not None
    request.sampling_params.routed_experts_prompt_start = request.num_prompt_tokens
    scheduler.aux_output_connector = _aux_output_connector(scheduler)
    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()
    assert scheduler_output.aux_output_connector_metadata is not None
    assert scheduler_output.aux_output_connector_metadata.requests == {
        request.request_id: request.num_prompt_tokens
    }

    outputs = scheduler.update_from_output(
        scheduler_output,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[0]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            aux_output_connector_output={
                request.request_id: AuxRequestOutput(
                    request.num_prompt_tokens,
                    np.empty((0, 1, 1), dtype=np.uint8),
                )
            },
        ),
    )

    output = outputs[request.client_index].outputs[0]
    assert output.new_token_ids == [0]
    assert output.routed_experts is not None
    assert output.routed_experts.shape == (0, 1, 1)


def test_routed_experts_hashes_follow_scheduled_tokens():
    scheduler = create_scheduler(enable_prefix_caching=True, max_num_batched_tokens=64)
    scheduler.aux_output_connector = _aux_output_connector(scheduler)
    (request,) = create_requests(
        num_requests=1, num_tokens=160, max_tokens=20, ignore_eos=True
    )
    scheduler.add_request(request)

    sent: list[bytes] = []
    num_sent_per_step = []
    while not request.is_finished():
        num_computed = request.num_computed_tokens
        scheduler_output = scheduler.schedule()
        num_scheduled = scheduler_output.num_scheduled_tokens[request.request_id]
        metadata = scheduler_output.aux_output_connector_metadata
        assert metadata is not None
        sent.extend(metadata.block_hashes.get(request.request_id, ()))
        num_sent_per_step.append(len(sent))

        sampled = num_computed + num_scheduled >= request.num_tokens
        scheduler.update_from_output(
            scheduler_output,
            ModelRunnerOutput(
                req_ids=[request.request_id],
                sampled_token_ids=[[0]] if sampled else [[]],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
                aux_output_connector_output={
                    request.request_id: AuxRequestOutput(
                        0,
                        np.zeros((num_computed + num_scheduled, 1, 1), np.uint8),
                    )
                },
            ),
        )

    assert num_sent_per_step == [4, 8, 10] + [10] * 15 + [11] * 4
    assert sent == request.block_hashes[:11]


@pytest.mark.parametrize(
    "external_tokens,max_cache_hit,sliding_window,expected_hit",
    [
        (0, 79, None, 64),
        (0, 40, None, 32),
        (0, 40, 32, 32),
        (32, 79, None, 32),
        (32, 16, None, 0),
        (31, 79, None, 0),
        (32, 79, 32, 32),
        (32, 16, 32, 0),
        (32, 0, None, 0),
    ],
    ids=[
        "local",
        "local-truncated",
        "local-sliding-window-truncated",
        "external",
        "external-dropped",
        "external-mid-block",
        "external-sliding-window",
        "external-sliding-window-dropped",
        "none",
    ],
)
def test_prefix_hit_is_capped_at_retained_auxiliary_outputs(
    external_tokens, max_cache_hit, sliding_window, expected_hit
):
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        kv_cache_layer_config=(
            SlidingWindowManager.layer_config(
                AttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
                sliding_window=sliding_window,
            )
            if sliding_window
            else None
        ),
        use_kv_connector=(
            mock_kv(matched_tokens=external_tokens, is_async=False)
            if external_tokens
            else None
        ),
    )
    first, second = create_requests(num_requests=2, num_tokens=80, same_prompt=True)
    if not external_tokens:
        scheduler.add_request(first)
        scheduler.schedule()
        scheduler.finish_requests(first.request_id, RequestStatus.FINISHED_ABORTED)
    connector = _aux_output_connector(scheduler)
    connector.max_cache_hit = Mock(  # type: ignore[method-assign]
        return_value=max_cache_hit
    )
    scheduler.aux_output_connector = connector
    scheduler.add_request(second)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens[second.request_id] == 80 - expected_hit


@pytest.mark.parametrize(
    "loaded_tokens,prompt_start,external_tokens,expected_tokens",
    [(80, 0, 0, 80), (79, 0, 0, 80), (80, 79, 15, 1)],
    ids=["returns-prompt", "returns-prompt-mid-block", "returns-from-prompt-end"],
)
def test_kv_loaded_without_auxiliary_outputs_is_hit_before_emit_start(
    loaded_tokens, prompt_start, external_tokens, expected_tokens
):
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        use_kv_connector=mock_kv(matched_tokens=loaded_tokens, is_async=True),
    )
    scheduler.aux_output_connector = _aux_output_connector(scheduler)
    first, second = create_requests(num_requests=2, num_tokens=80, same_prompt=True)
    assert second.sampling_params is not None
    assert first.sampling_params is not None
    second.sampling_params = second.sampling_params.clone()
    first.sampling_params.routed_experts_prompt_start = 80
    second.sampling_params.routed_experts_prompt_start = prompt_start
    scheduler.add_request(first)
    scheduler.update_from_output(
        scheduler.schedule(),
        ModelRunnerOutput(
            req_ids=[],
            kv_connector_output=KVConnectorOutput(finished_recving={first.request_id}),
        ),
    )
    assert scheduler.schedule().num_scheduled_tokens == {first.request_id: 1}
    scheduler.finish_requests(first.request_id, RequestStatus.FINISHED_ABORTED)
    assert scheduler.connector is not None
    scheduler.connector.get_num_new_matched_tokens = Mock(  # type: ignore[method-assign]
        return_value=(external_tokens, False)
    )
    scheduler.add_request(second)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {second.request_id: expected_tokens}
    assert output.aux_output_connector_metadata is not None
    assert output.aux_output_connector_metadata.retained_block_hashes is None


def test_evicted_blocks_release_their_auxiliary_outputs_past_capacity():
    scheduler = create_scheduler(enable_prefix_caching=True, num_blocks=5)
    scheduler.aux_output_connector = _aux_output_connector(scheduler)
    first, second, third = create_requests(num_requests=3, num_tokens=64)
    for request in (first, second):
        scheduler.add_request(request)
        scheduler.schedule()
        scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)

    scheduler.add_request(third)
    metadata = scheduler.schedule().aux_output_connector_metadata
    assert metadata is not None

    assert list(metadata.retained_block_hashes) == second.block_hashes
    assert list(metadata.released_block_hashes) == first.block_hashes[:3]


@pytest.mark.parametrize(
    "with_config,params,expected",
    [
        (True, {"watermarking": True}, True),
        (True, {"watermarking": False}, False),
        (True, {"watermarking": True, "temperature": 0.0}, False),
        (True, {"watermarking": True, "trace_decode_token_ids": [0]}, False),
        (False, {"watermarking": True}, None),
    ],
)
def test_first_output_reports_watermarking(with_config, params, expected):
    """EngineCore sends the flag it applied on the first output only."""
    scheduler = create_scheduler()
    if with_config:
        scheduler.vllm_config.watermark_config = WatermarkConfig(key=42)
    (request,) = create_requests(num_requests=1, max_tokens=2, ignore_eos=True)
    for name, value in params.items():
        setattr(request.sampling_params, name, value)
    scheduler.add_request(request)

    reported = []
    for _ in range(2):
        scheduler_output = scheduler.schedule()
        model_output = ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[0]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )
        outputs = scheduler.update_from_output(scheduler_output, model_output)
        reported.append(outputs[0].outputs[0].watermarking)

    assert reported == [expected, None]


def test_finish_request():
    scheduler = create_scheduler()
    scheduler.aux_output_connector = Mock()
    requests = create_requests(num_requests=10)
    for request in requests:
        scheduler.add_request(request)

    for i, request in enumerate(requests):
        scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
        assert request.request_id not in scheduler.requests
        assert len(scheduler.waiting) == 9 - i
        scheduler.aux_output_connector.request_finished.assert_called_with(request)


def test_get_num_unfinished_requests():
    scheduler = create_scheduler()
    requests = create_requests(num_requests=10)
    for request in requests:
        scheduler.add_request(request)

    for i, request in enumerate(requests):
        scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_STOPPED)
        assert scheduler.get_num_unfinished_requests() == len(requests) - i - 1


def test_max_num_active_seqs_caps_admission():
    """Admission is capped by max_num_active_seqs, not max_num_seqs."""
    scheduler = create_scheduler(max_num_seqs=16, max_num_active_seqs=3)
    requests = create_requests(num_requests=10)
    for request in requests:
        scheduler.add_request(request)

    output = scheduler.schedule()

    assert len(output.scheduled_new_reqs) == 3
    assert len(scheduler.running) == 3
    assert len(scheduler.waiting) == 7
    # Execution capacity is untouched.
    assert scheduler.max_num_running_reqs == 16


def test_new_request_sends_only_uncached_prompt_embeds():
    """A request sends workers only the prompt_embeds rows past its prefix-cache
    hit: B shares two cached 16-row blocks with A."""
    scheduler = create_scheduler(enable_prefix_caching=True)
    init_none_hash(sha256)
    block_hasher = get_request_block_hasher(16, sha256)
    shared = torch.randn(40, 8)

    def request(request_id: str) -> Request:
        sampling_params = SamplingParams(max_tokens=4)
        sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
        return Request(
            request_id=request_id,
            prompt_token_ids=None,
            sampling_params=sampling_params,
            pooling_params=None,
            prompt_embeds=torch.cat([shared, torch.randn(8, 8)]),
            block_hasher=block_hasher,
        )

    scheduler.add_request(request("a"))
    (new_a,) = scheduler.schedule().scheduled_new_reqs
    assert new_a.prompt_embeds_offset == 0
    scheduler.add_request(b := request("b"))
    (new_b,) = scheduler.schedule().scheduled_new_reqs

    assert new_b.prompt_embeds_offset == 32
    assert b.prompt_embeds is not None and new_b.prompt_embeds is not None
    torch.testing.assert_close(new_b.prompt_embeds, b.prompt_embeds[32:])
    assert new_b.prompt_len == 48


def _bind_hisparse_connector(scheduler):
    connector = object.__new__(HiSparseConnector)
    connector.connector_scheduler = HiSparseConnectorScheduler(async_speculative=False)
    from tests.v1.core.test_prefix_caching import make_hisparse_kv_cache_manager

    coordinator = get_hisparse_coordinator(make_hisparse_kv_cache_manager(16, 16))
    connector.connector_scheduler.bind_coordinator(coordinator)
    composite = object.__new__(MultiConnector)
    composite._connectors = (connector,)
    scheduler.connector = composite
    return coordinator


def test_pending_hisparse_write_back_keeps_scheduler_alive():
    """A final host write-back must complete after the last request finishes."""
    scheduler = create_scheduler()
    coordinator = _bind_hisparse_connector(scheduler)
    pending = coordinator.pending_transfers
    pending[0] = Mock()
    assert scheduler.has_requests()
    pending.clear()
    assert not scheduler.has_requests()


@pytest.mark.parametrize(
    "enable_prefix_caching, prompt_logprobs",
    [
        (False, None),
        (True, 5),
    ],
)
def test_schedule(enable_prefix_caching: bool, prompt_logprobs: int | None):
    """Test scheduling.
    Two cases: default APC/no prompt logprobs; APC=True + prompt logprobs
    """
    scheduler = create_scheduler(enable_prefix_caching=enable_prefix_caching)
    requests = create_requests(num_requests=10, prompt_logprobs=prompt_logprobs)
    for request in requests:
        scheduler.add_request(request)

    # Test initial scheduling
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == len(requests)
    assert output.scheduled_cached_reqs.num_reqs == 0
    assert len(output.finished_req_ids) == 0
    # Verify all requests are scheduled.
    for req_id, num_tokens in output.num_scheduled_tokens.items():
        assert num_tokens == len(requests[int(req_id)].prompt_token_ids)

    # Verify requests moved from waiting to running
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == len(requests)
    for i, request in enumerate(requests):
        assert scheduler.running[i] == request


def test_pooling_chunked_prefill_can_finish_at_max_model_len():
    scheduler = create_scheduler(
        max_num_seqs=1, max_model_len=8, max_num_batched_tokens=4, runner="pooling"
    )
    assert scheduler.max_model_len == 8
    request = Request(
        request_id="pool",
        prompt_token_ids=[1] * 8,
        sampling_params=None,
        pooling_params=PoolingParams(task="embed"),
    )
    scheduler.add_request(request)

    scheduler.schedule()
    # The final chunk must reach max_model_len, not stop one token short.
    assert scheduler.schedule().num_scheduled_tokens == {"pool": 4}


def test_scheduler_stats_route_to_existing_output_client():
    scheduler = create_scheduler()
    request = create_requests(num_requests=1)[0]
    request.client_index = 1
    scheduler.add_request(request)

    scheduler_output = scheduler.schedule()
    iteration_record = SchedulerIterationDetails(0, 1, 10, 0, 0, elapsed_ms=1.5)
    model_output = ModelRunnerOutput(
        req_ids=[request.request_id],
        sampled_token_ids=[[1000]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        iteration_records=[iteration_record],
    )

    engine_core_outputs = scheduler.update_from_output(scheduler_output, model_output)

    assert 0 not in engine_core_outputs
    assert engine_core_outputs[1].scheduler_stats is not None
    assert engine_core_outputs[1].scheduler_stats.iteration_records == [
        iteration_record
    ]
    assert len(engine_core_outputs[1].outputs) == 1


def test_scheduler_publishes_lookahead_blocks_at_allocation():
    """A lookahead block is published once its lookahead token exists: prompt
    blocks at their own allocation, the block ending at the first sampled
    token at the allocation after it is sampled."""
    block_size = 2
    init_none_hash(sha256)
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        block_size=block_size,
        max_num_batched_tokens=16,
    )

    def make_request(request_id: str, prompt_token_ids: list[int]) -> Request:
        return Request(
            request_id=request_id,
            prompt_token_ids=prompt_token_ids,
            sampling_params=SamplingParams(max_tokens=3, ignore_eos=True),
            pooling_params=None,
            block_hasher=get_request_block_hasher(block_size, sha256, 1),
        )

    def num_cached_tokens(prompt_token_ids: list[int]) -> int:
        probe = make_request("probe", prompt_token_ids)
        return scheduler.kv_cache_manager.get_computed_blocks(probe)[1]

    request = make_request("first", [0, 1, 2, 3])
    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()
    # Block [2, 4) waits for its lookahead token, the first sampled one.
    assert num_cached_tokens([0, 1, 2, 3, 5, 7]) == block_size

    scheduler.update_from_output(
        scheduler_output,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[5]],
        ),
    )
    scheduler.schedule()
    assert num_cached_tokens([0, 1, 2, 3, 5, 7]) == 2 * block_size
    assert num_cached_tokens([0, 1, 2, 3, 6, 7]) == block_size


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("lookahead", [0, 1])
@pytest.mark.parametrize("ending", ["prefill", "accepted", "stop", "rejected"])
def test_finished_spec_request_caches_completed_blocks(
    async_scheduling, lookahead, ending
):
    """Final output can make a computed block's hash available before freeing it."""
    block_size = 4
    init_none_hash(sha256)
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        block_size=block_size,
        num_speculative_tokens=2,
        speculative_method="ngram_gpu",
        async_scheduling=async_scheduling,
    )
    hasher = get_request_block_hasher(block_size, sha256, lookahead)
    prompt = list(range(4 if ending == "prefill" else 2))
    request = Request(
        request_id="producer",
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(
            max_tokens={"prefill": 1, "rejected": 2}.get(ending, 4),
            ignore_eos=True,
            stop_token_ids=[4] if ending == "stop" else None,
        ),
        pooling_params=None,
        block_hasher=hasher,
    )

    def finish_step(output, tokens):
        scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=[request.request_id],
                sampled_token_ids=[tokens],
            ),
        )

    scheduler.add_request(request)
    output = scheduler.schedule()
    if ending == "prefill":
        finish_step(output, [4])
    else:
        finish_step(output, [2])
        scheduler.update_draft_token_ids(
            DraftTokenIds(req_ids=[request.request_id], draft_token_ids=[[3, 4]])
        )
        output = scheduler.schedule()
        finish_step(output, [8] if ending == "rejected" else [3, 4, 5])

    assert request.is_finished()
    assert request.num_output_placeholders == 0
    probe = Request(
        request_id="probe",
        prompt_token_ids=list(request.all_token_ids) + [99] * block_size,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=hasher,
    )
    expected = 0 if ending == "rejected" else block_size
    assert scheduler.kv_cache_manager.get_computed_blocks(probe)[1] == expected


@pytest.mark.parametrize("num_spec_tokens", [None, 2])
def test_async_output_does_not_cache_inflight_tokens(num_spec_tokens):
    """A returned token ID does not prove that its next-step KV is ready."""
    init_none_hash(sha256)
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        block_size=1,
        async_scheduling=True,
        num_speculative_tokens=num_spec_tokens,
        speculative_method="ngram_gpu" if num_spec_tokens else None,
    )
    hasher = get_request_block_hasher(1, sha256)
    request = Request(
        request_id="producer",
        prompt_token_ids=[0, 1],
        sampling_params=SamplingParams(max_tokens=16, ignore_eos=True),
        pooling_params=None,
        block_hasher=hasher,
    )
    scheduler.add_request(request)
    first = scheduler.schedule()
    second = scheduler.schedule()
    assert second.num_scheduled_tokens[request.request_id] > 0
    scheduler.update_from_output(
        first,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[2]],
        ),
    )
    probe = Request(
        request_id="probe",
        prompt_token_ids=[0, 1, 2, 3],
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=hasher,
    )
    assert scheduler.kv_cache_manager.get_computed_blocks(probe)[1] == 2


@pytest.mark.parametrize("recovery", ["resident", "preempt", "reset"])
def test_streaming_lookahead_hashes_follow_recomputed_kv(recovery):
    """Recomputation uses the continuation's tokens without re-keying resident KV."""
    block_size = 4
    model_config = ModelConfig(
        model="Qwen/Qwen3-Next-80B-A3B-Instruct",
        max_model_len=128,
        skip_tokenizer_init=True,
    )
    scheduler = create_scheduler(
        model=model_config.model,
        max_model_len=128,
        max_num_batched_tokens=128,
        enable_prefix_caching=True,
        block_size=block_size,
        speculative_config=SpeculativeConfig(
            method="mtp",
            num_speculative_tokens=1,
            target_model_config=model_config,
            target_parallel_config=ParallelConfig(),
        ),
    )
    assert scheduler.num_hash_lookahead_tokens == 1
    init_none_hash(sha256)
    hasher = get_request_block_hasher(block_size, sha256, 1)

    def request(request_id, tokens, max_tokens=16, resumable=False):
        return Request(
            request_id=request_id,
            prompt_token_ids=list(tokens),
            sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
            pooling_params=None,
            block_hasher=hasher,
            resumable=resumable,
        )

    session = request("session", [1, 2, 3], max_tokens=2, resumable=True)
    scheduler.add_request(session)

    def step(token):
        output = scheduler.schedule()
        scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=[session.request_id],
                sampled_token_ids=[[token]],
            ),
        )

    step(4)
    step(5)
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    manager = scheduler.kv_cache_manager
    old_block = manager.get_block_ids(session.request_id)[0][0]
    old_key = manager.get_block_hash_info(old_block).block_hash
    old_hash = session.block_hashes[0]
    assert old_key is not None
    old_probe = request("old", [1, 2, 3, 4, 5, 100])
    assert manager.get_computed_blocks(old_probe)[1] == block_size

    scheduler.add_request(request("session", [42, 43, 44], resumable=True))
    assert list(session.all_token_ids) == [1, 2, 3, 4, 42, 43, 44]
    step(99)
    assert session.block_hashes[0] == old_hash
    assert manager.get_block_hash_info(old_block).block_hash == old_key
    current = request("current", session.all_token_ids)
    assert current.block_hashes[0] != old_hash
    assert manager.get_computed_blocks(current)[1] == 0
    if recovery == "resident":
        return

    if recovery == "reset":
        assert scheduler.reset_prefix_cache(reset_running_requests=True)
    else:
        scheduler.running.remove(session)
        scheduler._preempt_request(session, 0.0)
    assert session.num_computed_tokens == 0
    output = scheduler.schedule()
    assert session.block_hashes == current.block_hashes
    assert output.num_scheduled_tokens[session.request_id] == session.num_tokens
    new_blocks, hit_tokens, _ = manager.get_computed_blocks(current)
    assert hit_tokens == block_size
    old_blocks, old_hit_tokens, _ = manager.get_computed_blocks(old_probe)
    if recovery == "reset":
        assert old_hit_tokens == 0
    else:
        assert old_hit_tokens == block_size
        assert old_blocks.get_block_ids()[0][0] == old_block
        assert new_blocks.get_block_ids()[0][0] != old_block
        assert manager.get_block_hash_info(old_block).block_hash == old_key


def test_schedule_multimodal_requests():
    scheduler = create_scheduler(model="llava-hf/llava-1.5-7b-hf")
    mm_positions = [[PlaceholderRange(offset=i, length=100)] for i in range(10)]
    requests = create_requests(
        num_requests=10,
        num_tokens=200,
        mm_positions=mm_positions,
    )
    for request in requests:
        scheduler.add_request(request)

    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == len(requests)
    assert output.scheduled_cached_reqs.num_reqs == 0
    assert len(output.finished_req_ids) == 0
    for req_id, num_tokens in output.num_scheduled_tokens.items():
        assert num_tokens == len(requests[int(req_id)].prompt_token_ids)
    assert len(output.scheduled_encoder_inputs) == 10
    for encoder_input in output.scheduled_encoder_inputs.values():
        assert len(encoder_input) == 1


def test_async_scheduling_pp_allows_rescheduling_with_output_placeholders():
    """Async scheduling + PP: allow multi-step in-flight scheduling per request."""
    scheduler = create_scheduler(async_scheduling=True, pipeline_parallel_size=2)
    (req,) = create_requests(num_requests=1, num_tokens=8)
    scheduler.add_request(req)

    _ = scheduler.schedule()
    assert req.num_output_placeholders > 0

    # Same-request decodes are staggered by pp_size steps to match the
    # worker-side sampled-token broadcast cadence.
    output = scheduler.schedule()
    assert req.request_id not in output.num_scheduled_tokens

    # before any update_from_output, we still expect the request can be
    # scheduled again (multi-step in-flight).
    output = scheduler.schedule()
    assert req.request_id in output.num_scheduled_tokens


def test_max_loras_counts_running_request_awaiting_output():
    """PP: a running request with its prompt fully scheduled is skipped until
    its output returns, but still holds its LoRA slot, so a request with
    another adapter must not be admitted in the meantime."""
    scheduler = create_scheduler(
        pipeline_parallel_size=2, lora_config=LoRAConfig(max_loras=1)
    )
    req_a, req_b = create_requests(num_requests=2, num_tokens=8, req_ids=["a", "b"])
    req_a.lora_request = LoRARequest("lora-a", 1, "/path/a")
    req_b.lora_request = LoRARequest("lora-b", 2, "/path/b")

    scheduler.add_request(req_a)
    assert scheduler.schedule().num_scheduled_tokens == {"a": 8}

    scheduler.add_request(req_b)
    assert scheduler.schedule().num_scheduled_tokens == {}
    assert req_b.status == RequestStatus.WAITING


def test_max_loras_counts_running_request_skipped_for_encoder_budget():
    """No PP: a running request skipped because earlier requests used up the
    step's encoder compute budget still holds its LoRA slot."""
    scheduler = create_scheduler(lora_config=LoRAConfig(max_loras=2))
    scheduler.max_num_encoder_input_tokens = 100
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=1000)
    # a: two 100-token images, one per step; b: image at 50, after a's.
    req_a, req_b = create_requests(
        num_requests=2,
        num_tokens=300,
        mm_positions=[
            [
                PlaceholderRange(offset=0, length=100),
                PlaceholderRange(offset=150, length=100),
            ],
            [PlaceholderRange(offset=50, length=100)],
        ],
        req_ids=["a", "b"],
    )
    (req_c,) = create_requests(num_requests=1, num_tokens=10, req_ids=["c"])
    req_a.lora_request = LoRARequest("lora-a", 1, "/path/a")
    req_b.lora_request = LoRARequest("lora-b", 2, "/path/b")
    req_c.lora_request = LoRARequest("lora-c", 3, "/path/c")

    scheduler.add_request(req_a)
    scheduler.add_request(req_b)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"a": 150, "b": 50}
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=["a", "b"],
            sampled_token_ids=[[], []],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )

    # a's second image uses the whole encoder budget, so b is skipped; c
    # (a third adapter) must still wait.
    scheduler.add_request(req_c)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"a": 150}
    assert req_c.status == RequestStatus.WAITING


@pytest.mark.parametrize("long_prefill_token_threshold", [0, 128])
@pytest.mark.parametrize("cached_first_image", [False, True])
def test_encoder_cache_pressure_respects_disabled_chunked_prefill(
    long_prefill_token_threshold,
    cached_first_image,
):
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=1024,
        enable_chunked_prefill=False,
        async_scheduling=True,
        long_prefill_token_threshold=long_prefill_token_threshold,
        encoder_cache_size=700,
    )
    mm_positions = [
        [PlaceholderRange(offset=100, length=300)],
        [PlaceholderRange(offset=100, length=450)],
    ]
    mm_hashes = [["busy"], ["new"]]
    cache = scheduler.encoder_cache_manager
    if cached_first_image:
        cached_position = PlaceholderRange(offset=0, length=100)
        (primer,) = create_requests(
            num_requests=1,
            num_tokens=800,
            req_ids=["cache-primer"],
            mm_positions=[[cached_position]],
            mm_hashes_list=[["cached"]],
        )
        cache.allocate(primer, 0)
        cache.free(primer)
        mm_positions[1].insert(0, cached_position)
        mm_hashes[1].insert(0, "cached")
        assert cache.freeable["cached"] == 100

    first, second = (
        create_requests(
            num_requests=1,
            num_tokens=num_tokens,
            max_tokens=1,
            req_ids=[req_id],
            mm_positions=[positions],
            mm_hashes_list=[hashes],
        )[0]
        for req_id, num_tokens, positions, hashes in zip(
            ["first", "second"], [400, 600], mm_positions, mm_hashes
        )
    )
    scheduler.add_request(first)
    scheduler.add_request(second)

    # The first image leaves too little encoder cache for the second, which
    # must not be split before its image.
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {first.request_id: 400}
    assert second.status == RequestStatus.WAITING
    assert second.num_computed_tokens == 0
    assert not cache.get_cached_input_ids(second)
    if cached_first_image:
        assert cache.cached["cached"] == set()
        assert cache.freeable["cached"] == 100

    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=[first.request_id],
            sampled_token_ids=[[EOS_TOKEN_ID]],
        ),
    )
    assert scheduler.schedule().num_scheduled_tokens == {second.request_id: 600}


@pytest.mark.parametrize("async_scheduling", [True, False], ids=["async", "sync"])
@pytest.mark.parametrize(
    "big_images",
    [
        [(10, 250), (260, 250), (510, 250), (760, 250)],
        # The only image starts at token 0, so the request is cut to 0 tokens.
        [(0, 800)],
    ],
    ids=["four-images", "cut-to-zero"],
)
def test_encoder_deferred_request_is_not_overtaken(async_scheduling, big_images):
    """With chunked prefill off, a request deferred for encoder cache space is
    scheduled at the next step while one-image requests keep arriving, also
    when steps overlap (#67292)."""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=1024,
        enable_chunked_prefill=False,
        async_scheduling=async_scheduling,
    )
    num_small = 0

    def add_small():
        nonlocal num_small
        num_small += 1
        (request,) = create_requests(
            num_requests=1,
            num_tokens=300,
            max_tokens=1,
            req_ids=[f"small{num_small}"],
            mm_positions=[[PlaceholderRange(offset=10, length=250)]],
            mm_hashes_list=[[f"small{num_small}"]],
        )
        scheduler.add_request(request)

    def finish(output):
        req_ids = list(output.num_scheduled_tokens)
        scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=[[EOS_TOKEN_ID] for _ in req_ids],
            ),
        )

    for _ in range(3):
        add_small()
    in_flight = [scheduler.schedule()]
    (big,) = create_requests(
        num_requests=1,
        num_tokens=1020,
        max_tokens=1,
        req_ids=["big"],
        mm_positions=[[PlaceholderRange(offset=o, length=n) for o, n in big_images]],
        mm_hashes_list=[[f"big{i}" for i in range(len(big_images))]],
    )
    scheduler.add_request(big)
    add_small()
    add_small()
    if not async_scheduling:
        finish(in_flight.pop())
    # With async scheduling, step 1 is scheduled before step 0's output is
    # processed.
    assert scheduler.schedule().num_scheduled_tokens.get("big") == 1020


def test_schedule_partial_requests():
    """Test scheduling behavior with partial requests.

    This test verifies that:
    1. The scheduler can handle multiple partial requests in a single step when
       constrained by encoder budget.
    2. A request in RUNNING state may be unscheduled in subsequent steps if
       there is insufficient encoder budget.
    """
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=1024,
    )
    mm_positions = [[PlaceholderRange(offset=100, length=600)] for _ in range(3)]
    requests = create_requests(
        num_requests=3,
        num_tokens=800,
        mm_positions=mm_positions,
    )
    for request in requests:
        scheduler.add_request(request)

    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 3
    assert output.scheduled_cached_reqs.num_reqs == 0
    assert len(output.finished_req_ids) == 0

    assert scheduler.max_num_encoder_input_tokens == 1024
    # The first request is scheduled fully.
    assert output.num_scheduled_tokens[requests[0].request_id] == 800
    # The second request is scheduled partially.
    # The <img> tokens are not scheduled because of the encoder budget.
    assert output.num_scheduled_tokens[requests[1].request_id] == 100
    # The third request is also scheduled partially.
    # The <img> tokens are not scheduled because of the encoder budget.
    assert output.num_scheduled_tokens[requests[2].request_id] == 100
    model_runner_output = ModelRunnerOutput(
        req_ids=[request.request_id for request in requests],
        # Only the first request has a sampled token id because
        # the rest requests are still being prefilled.
        sampled_token_ids=[[0], [], []],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_runner_output)

    # Schedule the next step.
    # Only the first and second requests are scheduled.
    # The third request is in the RUNNING state but not scheduled in this step
    # because of the encoder budget.
    output = scheduler.schedule()
    assert len(scheduler.running) == 3
    assert len(output.scheduled_new_reqs) == 0
    assert output.scheduled_cached_reqs.num_reqs == 2
    assert len(output.finished_req_ids) == 0
    assert output.num_scheduled_tokens[requests[0].request_id] == 1
    assert output.num_scheduled_tokens[requests[1].request_id] == 700
    assert requests[2].request_id not in output.num_scheduled_tokens


def test_encoder_only_prompt_longer_than_budget_is_chunked():
    """The engine switches chunked prefill off for an encoder-only instance,
    but the token budget must still split its prompt across steps instead of
    leaving the request waiting forever."""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=1024,
        max_model_len=4096,
        mm_encoder_only=True,
    )
    # EngineCore turns this off after config validation whenever the instance
    # holds no KV cache, which is every encoder-only instance.
    scheduler.scheduler_config.enable_chunked_prefill = False
    (request,) = create_requests(
        num_requests=1,
        num_tokens=2500,
        mm_positions=[[PlaceholderRange(offset=100, length=600)]],
    )
    scheduler.add_request(request)

    def advance(output):
        scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=[request.request_id],
                sampled_token_ids=[[]],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )

    first = scheduler.schedule()
    assert first.num_scheduled_tokens[request.request_id] == 1024
    assert request.request_id in first.scheduled_encoder_inputs
    advance(first)

    second = scheduler.schedule()
    assert second.num_scheduled_tokens[request.request_id] == 1024
    advance(second)

    third = scheduler.schedule()
    assert third.num_scheduled_tokens[request.request_id] == 452


@pytest.mark.parametrize("has_running", [True, False])
def test_schedule_prefills_gating(has_running: bool):
    """DP prefill-balancing gate: when `throttle_prefills` is True, a new
    WAITING (prefill) request is deferred ONLY if this rank has running work to
    protect. With no running requests, the prefill is admitted regardless (so a
    throttled step is never wasted as a dummy), and running/decode requests are
    unaffected. Once the cadence allows prefills again, the request is admitted.
    """
    scheduler = create_scheduler(max_num_seqs=16, max_num_batched_tokens=8192)

    if has_running:
        # Establish a running (decode) request via a prefill + output step.
        (running_req,) = create_requests(num_requests=1, num_tokens=8, req_ids=["run0"])
        scheduler.add_request(running_req)
        output = scheduler.schedule()
        assert len(output.scheduled_new_reqs) == 1
        scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=["run0"],
                sampled_token_ids=[[0]],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )
        assert len(scheduler.running) == 1

    # Add a new WAITING (prefill) request, with prefills gated off.
    (new_req,) = create_requests(num_requests=1, num_tokens=8, req_ids=["new0"])
    scheduler.add_request(new_req)
    output = scheduler.schedule(throttle_prefills=True)

    if has_running:
        # There is running work to protect, so the new prefill is deferred...
        assert "new0" not in output.num_scheduled_tokens
        assert new_req.status == RequestStatus.WAITING
        # ...while the running/decode request keeps being scheduled.
        assert "run0" in output.num_scheduled_tokens
        # When the cadence allows prefills again, the request is admitted.
        output = scheduler.schedule()

    # No running work to protect (or cadence now open): the prefill is admitted.
    assert "new0" in output.num_scheduled_tokens
    assert any(r.req_id == "new0" for r in output.scheduled_new_reqs)


def _setup_cache_aware(num_tokens: int = 48, **kwargs):
    """A scheduler where `warm`'s prompt is already cached and `cold`'s is not.

    Returns `(scheduler, warm, cold)`, with neither request added yet.

    The threshold is pinned rather than inherited. These fixtures sit at ~0 KV
    cache usage, so under the shipped default of 0.5 the reorder would never
    run and every test below would pass without exercising it. Tests that are
    about the threshold itself pass their own value.
    """
    kwargs.setdefault("cache_aware_admission_threshold", 0)
    scheduler = create_scheduler(enable_prefix_caching=True, **kwargs)
    seed, warm = create_requests(
        num_requests=2,
        num_tokens=num_tokens,
        same_prompt=True,
        req_ids=["seed", "warm"],
    )
    # Only index 0 of a `same_prompt` batch collides with a distinct-prompt
    # batch, so index 1 here is a prompt no other request shares.
    cold = create_requests(
        num_requests=2, num_tokens=num_tokens, req_ids=["unused", "cold"]
    )[1]

    # Run `seed` far enough to leave its prompt in the prefix cache.
    scheduler.add_request(seed)
    output = scheduler.schedule()
    assert "seed" in output.num_scheduled_tokens
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=["seed"],
            sampled_token_ids=[[0]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    scheduler.finish_requests("seed", RequestStatus.FINISHED_ABORTED)

    assert scheduler.kv_cache_manager.get_num_cached_tokens(warm) > 0
    assert scheduler.kv_cache_manager.get_num_cached_tokens(cold) == 0
    return scheduler, warm, cold


def test_cache_aware_admission_prefers_cached_prefix():
    """Within the window, a request whose prefix is already cached is admitted
    ahead of one that would have to compute its own, so the cold request cannot
    evict blocks the resident one still needs.
    """
    scheduler, warm, cold = _setup_cache_aware(cache_aware_admission_window=4)
    scheduler.add_request(cold)
    scheduler.add_request(warm)

    output = scheduler.schedule()
    assert [r.req_id for r in output.scheduled_new_reqs] == ["warm", "cold"]


@pytest.mark.parametrize("window", [0, 4])
def test_cache_aware_admission_protects_resident_prefix_from_eviction(window: int):
    """The point of the reordering, not just its ordering.

    With the cache too small to hold both prompts, whichever request is
    admitted first keeps its blocks. Arrival order puts the cold request first,
    so only the reordering can stop it evicting the prefix the warm request
    still needs. `window=0` is the control: same setup, reordering off.
    """
    # 48-token prompts at block_size 16 are 3 blocks each; 5 blocks cannot hold
    # both, so admitting one evicts the other's cached prefix.
    scheduler, warm, cold = _setup_cache_aware(
        num_tokens=48,
        num_blocks=5,
        block_size=16,
        cache_aware_admission_window=window,
    )
    cached_before = scheduler.kv_cache_manager.get_num_cached_tokens(warm)
    assert cached_before > 0

    scheduler.add_request(cold)
    scheduler.add_request(warm)
    output = scheduler.schedule()
    scheduled = [r.req_id for r in output.scheduled_new_reqs]

    if window:
        # The warm request goes first and is admitted against its cached
        # prefix, so it computes fewer tokens than its prompt.
        assert scheduled[0] == "warm"
        assert output.num_scheduled_tokens["warm"] < warm.num_prompt_tokens
    else:
        # Arrival order wins: the cold request takes the blocks it needs and
        # the warm request's resident prefix is partly evicted, so the hit it
        # would have had shrinks and those tokens must be recomputed.
        assert scheduled[0] == "cold"
        assert scheduler.kv_cache_manager.get_num_cached_tokens(warm) < cached_before


def test_cache_aware_admission_keeps_blocked_and_started_requests_in_place():
    """Reordering is confined to plain waiting peers.

    A request in a blocked status, and one that is already partially computed,
    each keep their exact index; nothing is moved across them, and the queue
    beyond the window is untouched. This is the property that makes this a
    reorder among peers rather than a priority change.
    """
    scheduler, warm, cold = _setup_cache_aware(cache_aware_admission_window=4)

    blocked, started, tail = create_requests(
        num_requests=3, num_tokens=48, req_ids=["blocked", "started", "tail"]
    )
    # Enqueue everything as a plain waiting request first: a request that is
    # already blocked on arrival is routed to `skipped_waiting` instead, and
    # the guard under test is for one whose state changed while queued.
    for request in (cold, blocked, started, warm, tail):
        scheduler.add_request(request)
    blocked.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    started.num_computed_tokens = 16

    before = [r.request_id for r in scheduler.waiting]
    assert before == ["cold", "blocked", "started", "warm", "tail"]

    scheduler._reorder_waiting_by_cached_prefix()
    after = [r.request_id for r in scheduler.waiting]

    # Only `cold` and `warm` are plain waiting peers inside the 4-slot window,
    # so only they swap. `blocked` holds index 1, `started` holds index 2, and
    # `tail` sits beyond the window untouched.
    assert after == ["warm", "blocked", "started", "cold", "tail"]


def test_cache_aware_admission_does_not_look_past_the_window():
    """The window bounds how far a cached request can be promoted from, so a
    request outside it keeps its place in arrival order.
    """
    scheduler, warm, cold = _setup_cache_aware(cache_aware_admission_window=1)
    scheduler.add_request(cold)
    scheduler.add_request(warm)

    output = scheduler.schedule()
    assert [r.req_id for r in output.scheduled_new_reqs] == ["cold", "warm"]


def test_cache_aware_admission_skipped_below_threshold():
    """Below the usage threshold there are no evictions worth avoiding, so
    admission stays in arrival order.
    """
    scheduler, warm, cold = _setup_cache_aware(
        cache_aware_admission_window=4, cache_aware_admission_threshold=0.9
    )
    assert scheduler.kv_cache_manager.usage < 0.9
    scheduler.add_request(cold)
    scheduler.add_request(warm)

    output = scheduler.schedule()
    assert [r.req_id for r in output.scheduled_new_reqs] == ["cold", "warm"]


def test_cache_aware_admission_is_safe_on_a_mamba_spec():
    """The probe must not assume full attention.

    `get_num_cached_tokens` goes through the KV cache coordinator, so a group
    whose spec is not full attention has to be handled rather than crash. A
    Mamba group keeps recurrent state rather than a reusable token prefix, so
    the probe finds nothing to reuse and the reordering degrades to a no-op
    instead of shuffling the queue on meaningless scores.
    """
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        cache_aware_admission_window=4,
        cache_aware_admission_threshold=0.0,
        kv_cache_layer_config=MambaManager.layer_config(
            MambaSpec(block_size=16, shapes=((1, 1),), dtypes=(torch.float32,)),
            enable_prefix_caching=True,
        ),
    )
    assert scheduler.cache_aware_window == 4

    requests = create_requests(num_requests=3, num_tokens=48, req_ids=["a", "b", "c"])
    for request in requests:
        scheduler.add_request(request)

    # Probing is safe, reports no reusable prefix, and leaves arrival order.
    assert all(
        scheduler.kv_cache_manager.get_num_cached_tokens(r) == 0 for r in requests
    )
    scheduler._reorder_waiting_by_cached_prefix()
    assert [r.request_id for r in scheduler.waiting] == ["a", "b", "c"]


@pytest.mark.parametrize(
    "kwargs",
    [
        # Reordering by queue position is meaningless in a priority heap.
        {"scheduling_policy": "priority", "enable_prefix_caching": True},
        # Nothing to reorder by without a prefix cache.
        {"enable_prefix_caching": False},
    ],
)
def test_cache_aware_admission_requires_fcfs_and_prefix_caching(kwargs: dict):
    scheduler = create_scheduler(cache_aware_admission_window=4, **kwargs)
    assert scheduler.cache_aware_window == 0


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_short_conv_same_step_hit_waits_a_step(async_scheduling: bool):
    """A group that writes and reads its state in one launch (Inkling's short
    conv, `same_step_hits=False`) cannot read blocks another request fills in
    the same step. A copy of a prompt scheduled with it waits one step, then
    takes the full hit, even once it is the only request left: the deferral
    skips it for this step and never rejects it."""
    block_size = 16
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        block_size=block_size,
        async_scheduling=async_scheduling,
        mamba_layer_config=SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
            sliding_window=4,
            same_step_hits=False,
        ),
    )
    num_tokens = 3 * block_size + 5
    (a,) = create_requests(
        num_requests=1, num_tokens=num_tokens, max_tokens=1, req_ids=["a"]
    )
    (a_copy,) = create_requests(
        num_requests=1, num_tokens=num_tokens, max_tokens=1, req_ids=["a_copy"]
    )
    scheduler.add_request(a)
    scheduler.add_request(a_copy)

    output = scheduler.schedule()
    assert [r.req_id for r in output.scheduled_new_reqs] == ["a"]
    scheduler.update_from_output(
        output, ModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[0]])
    )
    assert a.is_finished()
    assert scheduler.get_request_counts() == (0, 1)
    assert a_copy.status == RequestStatus.WAITING

    output = scheduler.schedule()
    assert [r.req_id for r in output.scheduled_new_reqs] == ["a_copy"]
    assert output.num_scheduled_tokens["a_copy"] == num_tokens - 3 * block_size
    engine_outputs = scheduler.update_from_output(
        output, ModelRunnerOutput(req_ids=["a_copy"], sampled_token_ids=[[0]])
    )
    assert [o.finish_reason for o in engine_outputs[0].outputs] == [FinishReason.LENGTH]


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_short_conv_same_step_hit_admits_independent_request(async_scheduling: bool):
    """A deferred same-step hit on a `same_step_hits=False` group skips only
    the copy: an independent request queued behind it joins the first step
    when KV space allows, while the copy waits one step and takes the hit."""
    block_size = 16
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        block_size=block_size,
        async_scheduling=async_scheduling,
        mamba_layer_config=SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
            sliding_window=4,
            same_step_hits=False,
        ),
    )
    num_tokens = 3 * block_size + 5
    a, c = create_requests(
        num_requests=2, num_tokens=num_tokens, max_tokens=1, req_ids=["a", "c"]
    )
    (a_copy,) = create_requests(
        num_requests=1, num_tokens=num_tokens, max_tokens=1, req_ids=["a_copy"]
    )
    scheduler.add_request(a)
    scheduler.add_request(a_copy)
    scheduler.add_request(c)

    output = scheduler.schedule()
    assert [r.req_id for r in output.scheduled_new_reqs] == ["a", "c"]
    assert [r.request_id for r in scheduler.waiting] == ["a_copy"]
    assert a_copy.status == RequestStatus.WAITING
    scheduler.update_from_output(
        output, ModelRunnerOutput(req_ids=["a", "c"], sampled_token_ids=[[0], [0]])
    )
    assert a.is_finished() and c.is_finished()
    assert scheduler.get_request_counts() == (0, 1)

    output = scheduler.schedule()
    assert [r.req_id for r in output.scheduled_new_reqs] == ["a_copy"]
    assert output.scheduled_new_reqs[0].num_computed_tokens == 3 * block_size
    assert output.num_scheduled_tokens["a_copy"] == num_tokens - 3 * block_size
    engine_outputs = scheduler.update_from_output(
        output, ModelRunnerOutput(req_ids=["a_copy"], sampled_token_ids=[[0]])
    )
    assert [o.finish_reason for o in engine_outputs[0].outputs] == [FinishReason.LENGTH]
    assert scheduler.get_request_counts() == (0, 0)


def _setup_remote_kv_resume(num_prompt_tokens: int, matched_tokens: int):
    """Drive a remote-KV request `r2` to the resume point (async load complete)
    while another request `r1` is already decoding, so the step is throttle-
    eligible. Returns the scheduler. The connector matches `matched_tokens` of
    `r2`'s prompt; the rest (if any) is local prefill.
    """
    from tests.v1.kv_connector.unit.utils import create_model_runner_output

    BLOCK_SIZE = 16
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        use_kv_connector=mock_kv(matched_tokens=matched_tokens, is_async=True),
        block_size=BLOCK_SIZE,
    )
    # Distinct prompts so r2 gets no local prefix cache hit from r1, only the
    # connector's external async load.
    r1, r2 = create_requests(
        num_requests=2,
        num_tokens=num_prompt_tokens,
        max_tokens=20,
        block_size=BLOCK_SIZE,
        req_ids=["r1", "r2"],
    )

    # r1: drive through its async KV load into the running (decode) state, so
    # self.running is non-empty (which makes the next step throttle-eligible).
    scheduler.add_request(r1)
    _step_until_kv_transfer_finished(scheduler, ["r1"])
    output = scheduler.schedule()  # promote + schedule r1
    assert "r1" in output.num_scheduled_tokens
    scheduler.update_from_output(
        output, create_model_runner_output([r1], token_id=1000)
    )
    assert scheduler.running  # r1 now decoding

    # r2: a second remote-KV request; complete its async load while r1 decodes.
    scheduler.add_request(r2)
    output = scheduler.schedule()  # r1 decodes; r2 -> WAITING_FOR_REMOTE_KVS
    assert r2.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.update_from_output(
        output, create_model_runner_output([r1], finished_recving={"r2"})
    )
    assert "r2" in scheduler.finished_recving_kv_req_ids
    return scheduler


def test_throttle_prefills_excludes_fully_transferred_remote_kv():
    """A remote-KV resume whose whole prompt was transferred (no local prefill
    left, e.g. the decode side of P/D disaggregation) must NOT be throttled by
    the DP prefill cadence -- its single-token step has no prefill compute to
    defer, so delaying it would be pointless.
    """
    block_size = 16
    num_prompt = block_size * 2
    # Fully matched: the whole prompt is loaded remotely.
    scheduler = _setup_remote_kv_resume(num_prompt, matched_tokens=num_prompt)

    output = scheduler.schedule(throttle_prefills=True)
    assert "r2" in output.num_scheduled_tokens
    assert "r1" in output.num_scheduled_tokens


def test_throttle_prefills_defers_remote_kv_resume_with_local_prefill():
    """A remote-KV resume with local prefill still to compute (the connector
    only matched part of the prompt) IS throttled by the DP prefill cadence,
    like any other request doing local prefill compute this step.
    """
    block_size = 16
    num_prompt = block_size * 4
    # Half matched: the remaining half is local prefill compute.
    scheduler = _setup_remote_kv_resume(num_prompt, matched_tokens=num_prompt // 2)

    output = scheduler.schedule(throttle_prefills=True)
    assert "r2" not in output.num_scheduled_tokens  # deferred (has local prefill)
    assert "r1" in output.num_scheduled_tokens


def test_throttle_defers_inflight_prefill_chunk():
    """DP prefill balancing throttles ALL prefill compute on a throttled step,
    not just new admissions: an in-progress (chunked) prefill already in the
    running queue is also deferred, so the step runs decode-only, while a
    separate decode keeps being scheduled."""
    scheduler = create_scheduler(
        max_num_seqs=16, max_num_batched_tokens=50, enable_chunked_prefill=True
    )

    # A short request that finishes prefill in one step -> a running decode.
    (decode_req,) = create_requests(num_requests=1, num_tokens=4, req_ids=["dec0"])
    scheduler.add_request(decode_req)
    output = scheduler.schedule()
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=["dec0"],
            sampled_token_ids=[[0]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    assert decode_req in scheduler.running and not decode_req.is_prefill_chunk

    # A long request (80 tokens, budget 50) -> prefilled in chunks.
    (chunk_req,) = create_requests(num_requests=1, num_tokens=80, req_ids=["chk0"])
    scheduler.add_request(chunk_req)
    output = scheduler.schedule()  # first chunk of chk0 + decode of dec0
    assert output.num_scheduled_tokens["chk0"] > 0
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=["dec0", "chk0"],
            sampled_token_ids=[[0], []],  # no token sampled for partial prefill
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    assert chunk_req.is_prefill_chunk  # still mid-prefill, in running

    # Throttled step: the in-flight prefill chunk is deferred, the decode runs.
    output = scheduler.schedule(throttle_prefills=True)
    assert "chk0" not in output.num_scheduled_tokens
    assert "dec0" in output.num_scheduled_tokens

    # When the cadence opens again, the prefill chunk resumes.
    output = scheduler.schedule()
    assert "chk0" in output.num_scheduled_tokens


def test_throttle_capacity_bound_guard_admits():
    """Saturation guard: if a cadence-aligned release step cannot drain the
    waiting prefill queue (it ran out of token budget), the throttle backs off on
    the next step so the backlog cannot grow into a TTFT avalanche -- prefills are
    admitted even though throttle_prefills is set."""
    scheduler = create_scheduler(
        max_num_seqs=16, max_num_batched_tokens=200, enable_chunked_prefill=True
    )
    a, b = create_requests(num_requests=2, num_tokens=200, req_ids=["a", "b"])
    scheduler.add_request(a)
    scheduler.add_request(b)

    # Release step (throttle off): `a` fills the 200-token budget; `b` cannot be
    # reached, so the waiting queue is not drained -> capacity-bound.
    output = scheduler.schedule()
    assert "a" in output.num_scheduled_tokens
    assert "b" not in output.num_scheduled_tokens
    assert scheduler.prefill_capacity_bound

    # Throttle. Because the previous release was capacity-bound, the guard backs
    # off and `b` is admitted rather than stalling the backlog.
    output = scheduler.schedule(throttle_prefills=True)
    assert "b" in output.num_scheduled_tokens


def test_same_step_duplicate_encoder_input_stays_cached():
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=1024,
        max_model_len=2048,
    )
    request = create_requests(
        1,
        num_tokens=2000,
        req_ids=["repeated"],
        mm_hashes_list=[["image", "image", "image"]],
        mm_positions=[
            [PlaceholderRange(offset=offset, length=576) for offset in (0, 600, 1300)]
        ],
    )[0]
    scheduler.add_request(request)

    output = scheduler.schedule()
    assert output.scheduled_encoder_inputs == {request.request_id: [0]}
    first, duplicate, future = output.scheduled_new_reqs[0].mm_features
    assert first.data is not None
    assert duplicate.data is None
    assert future.data is not None
    _model_output(scheduler, output, [[]])

    # The second occurrence is partially consumed; the third is not scheduled.
    cache = scheduler.encoder_cache_manager
    assert cache.get_cached_input_ids(request) == {1}
    assert "image" not in cache.freeable

    # A reset drops the embedding, so the stripped duplicate is sent again.
    scheduler.reset_encoder_cache()
    output = scheduler.schedule()
    assert output.scheduled_encoder_inputs == {request.request_id: [1]}
    assert output.encoder_input_updates == {
        request.request_id: {0: None, 1: request.mm_features[1].data}
    }


@pytest.mark.parametrize("warm_encoder_cache", [False, True])
def test_no_mm_input_chunking(warm_encoder_cache: bool):
    # Disable multimodal input chunking.
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=1024,
        disable_chunked_mm_input=True,
        max_model_len=2048,
    )
    mm_positions = [[PlaceholderRange(offset=400, length=800)]]
    requests = create_requests(
        num_requests=1, num_tokens=1200, mm_positions=mm_positions
    )
    if warm_encoder_cache:
        cached_request = create_requests(
            num_requests=1,
            num_tokens=1200,
            mm_positions=mm_positions,
            req_ids=["cache-primer"],
        )[0]
        scheduler.encoder_cache_manager.allocate(cached_request, 0)
        scheduler.encoder_cache_manager.free(cached_request)

    for request in requests:
        scheduler.add_request(request)

    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 1
    assert output.scheduled_cached_reqs.num_reqs == 0
    assert len(output.finished_req_ids) == 0
    # We want to only see the 400 text tokens at the start scheduled
    assert output.num_scheduled_tokens[requests[0].request_id] == 400

    model_runner_output = ModelRunnerOutput(
        req_ids=[request.request_id for request in requests],
        sampled_token_ids=[[] for _ in range(len(requests))],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_runner_output)

    output = scheduler.schedule()
    assert len(scheduler.running) == 1
    assert len(output.scheduled_new_reqs) == 0
    assert output.scheduled_cached_reqs.num_reqs == 1
    assert len(output.finished_req_ids) == 0
    assert output.num_scheduled_tokens[requests[0].request_id] == 800
    if warm_encoder_cache:
        assert not output.scheduled_encoder_inputs

    # Test that we fail if we disable chunked mm input and use too small
    # of a max_num_batched_tokens for the mm input.
    with pytest.raises(ValueError):
        _ = create_scheduler(
            model="llava-hf/llava-1.5-7b-hf",
            max_num_batched_tokens=100,
            disable_chunked_mm_input=True,
        )


def test_no_mm_input_chunking_for_same_step_duplicate():
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=1024,
        disable_chunked_mm_input=True,
        max_model_len=2048,
    )
    request = create_requests(
        num_requests=1,
        num_tokens=1352,
        mm_hashes_list=[["image", "image"]],
        mm_positions=[
            [
                PlaceholderRange(offset=100, length=576),
                PlaceholderRange(offset=776, length=576),
            ]
        ],
    )[0]
    scheduler.add_request(request)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens[request.request_id] == 776
    assert output.scheduled_encoder_inputs == {request.request_id: [0]}


def test_no_mm_input_chunking_at_item_boundary():
    """A chunk starting exactly at a multimodal item must not split it.

    Regression test for issue #52306: the rollback guard only fired while
    `num_computed_tokens < start_pos`, so a chunk beginning exactly at the
    item skipped the check and could cover only part of it - silently breaking
    models with bidirectional attention over the item.
    """
    mm_positions = [[PlaceholderRange(offset=400, length=800)]]

    def ask(num_computed_tokens: int, num_new_tokens: int) -> int:
        # A fresh scheduler per call: the encoder cache is stateful.
        scheduler = create_scheduler(
            model="llava-hf/llava-1.5-7b-hf",
            max_num_batched_tokens=1024,
            disable_chunked_mm_input=True,
            max_model_len=2048,
        )
        request = create_requests(
            num_requests=1, num_tokens=1200, mm_positions=mm_positions
        )[0]
        return scheduler._try_schedule_encoder_inputs(
            request, num_computed_tokens, num_new_tokens, encoder_compute_budget=100_000
        )[1]

    # Starts before the item and cannot reach past it: stop just before it.
    assert ask(0, 500) == 400
    # Starts exactly at the item and cannot cover it: schedule nothing rather
    # than half an item.
    assert ask(400, 500) == 0
    # Starts exactly at the item and covers it: schedule it.
    assert ask(400, 800) == 800
    # Starts inside the item (a prefix cache hit ended there) and cannot finish
    # it: schedule nothing, never a negative count.
    assert ask(600, 500) == 0
    # Starts inside the item and finishes it: schedule the rest.
    assert ask(600, 600) == 600


def test_no_mm_input_chunking_after_prefix_cache_hit_inside_item():
    """A prefix cache hit can end inside a multimodal item (hits are block
    aligned). The rest of the item must then be scheduled in one step too."""
    block_size = 256
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=600,
        disable_chunked_mm_input=True,
        enable_prefix_caching=True,
        block_size=block_size,
        max_model_len=2048,
    )

    def image_request(req_id: str) -> Request:
        return create_requests(
            num_requests=1,
            num_tokens=590,
            mm_hashes_list=[["image"]],
            mm_positions=[[PlaceholderRange(offset=0, length=576)]],
            block_size=block_size,
            req_ids=[req_id],
        )[0]

    def step() -> dict[str, int]:
        output = scheduler.schedule()
        scheduler.update_from_output(output, make_output(scheduler))
        return output.num_scheduled_tokens

    # Caches the first two blocks, 512 of the 576 image tokens.
    scheduler.add_request(image_request("primer"))
    assert step() == {"primer": 590}

    # The text prefill leaves 600 - 560 - 1 = 39 tokens of budget, less than the
    # 64 image tokens left after the hit.
    scheduler.add_request(
        create_requests(
            num_requests=1, num_tokens=560, block_size=block_size, req_ids=["text"]
        )[0]
    )
    scheduler.add_request(image_request("hit"))
    assert step() == {"primer": 1, "text": 560}

    # The 64 image tokens and the 14 text tokens after them, in one chunk.
    assert step() == {"primer": 1, "text": 1, "hit": 78}


@pytest.mark.parametrize("enable_prefix_caching", [True, False])
def test_schedule_concurrent_partial_requests(enable_prefix_caching: bool):
    """Test scheduling behavior with concurrent partial requests.

    This test verifies that: there are multiple long prefill requests in the
    RUNNING state, and we can schedule them together.

    """
    scheduler = create_scheduler(
        model="facebook/opt-125m",
        max_num_batched_tokens=1024,
        long_prefill_token_threshold=400,
        enable_prefix_caching=enable_prefix_caching,
    )
    requests = create_requests(
        num_requests=3,
        num_tokens=800,
    )
    for request in requests:
        scheduler.add_request(request)

    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 3
    assert output.scheduled_cached_reqs.num_reqs == 0
    assert len(output.finished_req_ids) == 0

    # The first request is scheduled partially - 400.
    assert output.num_scheduled_tokens[requests[0].request_id] == 400
    # The second request is scheduled partially - 400.
    assert output.num_scheduled_tokens[requests[1].request_id] == 400
    # The third request is also scheduled partially - 1024 - 400 - 400 = 224.
    assert output.num_scheduled_tokens[requests[2].request_id] == 224
    model_runner_output = ModelRunnerOutput(
        req_ids=[request.request_id for request in requests],
        sampled_token_ids=[[] for _ in range(len(requests))],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_runner_output)

    # Schedule the next step. All three requests are running.
    # Processed the remaining prefills of the first and second requests.
    output1 = scheduler.schedule()
    assert len(scheduler.running) == 3
    assert len(output1.scheduled_new_reqs) == 0
    assert output1.scheduled_cached_reqs.num_reqs == 3
    assert len(output1.finished_req_ids) == 0
    assert output1.num_scheduled_tokens[requests[0].request_id] == 400
    assert output1.num_scheduled_tokens[requests[1].request_id] == 400
    assert output1.num_scheduled_tokens[requests[2].request_id] == 224

    # Schedule the third step. All three requests are running.
    # First and second requests are in the decode stage.
    # All the remaining tokens in the third request are processed.
    model_runner_output = ModelRunnerOutput(
        req_ids=[request.request_id for request in requests],
        sampled_token_ids=[[0], [0]] + [[] for _ in range(len(requests) - 2)],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output1, model_runner_output)
    output2 = scheduler.schedule()
    assert len(scheduler.running) == 3
    assert len(output2.scheduled_new_reqs) == 0
    assert output2.scheduled_cached_reqs.num_reqs == 3
    assert len(output2.finished_req_ids) == 0
    assert output2.num_scheduled_tokens[requests[0].request_id] == 1
    assert output2.num_scheduled_tokens[requests[1].request_id] == 1
    assert output2.num_scheduled_tokens[requests[2].request_id] == 800 - 224 - 224


def test_long_prefill_threshold_ignored_when_alone():
    """A lone long prefill is not capped by the threshold: it has no other
    request to starve."""
    scheduler = create_scheduler(
        max_num_batched_tokens=1024,
        long_prefill_token_threshold=400,
    )
    request = create_requests(num_requests=1, num_tokens=2000)[0]
    scheduler.add_request(request)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens[request.request_id] == 1024


def test_long_prefill_threshold_applies_with_other_requests():
    """The threshold caps the prefill as soon as another request is queued."""
    scheduler = create_scheduler(
        max_num_batched_tokens=1024,
        long_prefill_token_threshold=400,
    )
    long_req = create_requests(num_requests=1, num_tokens=2000)[0]
    short_req = create_requests(num_requests=1, num_tokens=10, req_ids=["short"])[0]
    for request in [long_req, short_req]:
        scheduler.add_request(request)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens[long_req.request_id] == 400
    assert output.num_scheduled_tokens[short_req.request_id] == 10


def test_long_prefill_threshold_floored_by_fair_share():
    """With the adaptive flag, the effective threshold never falls below the
    fair share of the token budget: max_num_batched_tokens / num queued +
    running requests."""
    scheduler = create_scheduler(
        max_num_batched_tokens=1024,
        long_prefill_token_threshold=100,
        long_prefill_token_threshold_adaptive=True,
    )
    long_req = create_requests(num_requests=1, num_tokens=2000)[0]
    short_req = create_requests(num_requests=1, num_tokens=10, req_ids=["short"])[0]
    for request in [long_req, short_req]:
        scheduler.add_request(request)

    output = scheduler.schedule()
    # 100 is below the fair share (1024 // 2 = 512), so the floor binds.
    assert output.num_scheduled_tokens[long_req.request_id] == 512
    assert output.num_scheduled_tokens[short_req.request_id] == 10


@pytest.mark.parametrize("enabled", [False, True])
def test_prefill_progress_reports_each_partial_chunk(enabled: bool):
    """Each chunk that samples nothing reports the remaining prefill work."""
    scheduler = create_scheduler(
        max_num_batched_tokens=16, max_model_len=256, enable_prefill_progress=enabled
    )
    request = create_requests(num_requests=1, num_tokens=64, max_tokens=2)[0]
    scheduler.add_request(request)

    def step(token_ids: list[int]) -> list[tuple[list[int], int | None]]:
        outputs = scheduler.update_from_output(
            scheduler.schedule(),
            ModelRunnerOutput(
                req_ids=[request.request_id], sampled_token_ids=[token_ids]
            ),
        )
        return [
            (output.new_token_ids, output.remaining_prefill_tokens)
            for batch in outputs.values()
            for output in batch.outputs
        ]

    progress = [step([]) for _ in range(3)]
    assert progress == ([[([], 48)], [([], 32)], [([], 16)]] if enabled else [[]] * 3)
    assert step([7]) == [([7], None)]


def test_prefill_progress_is_throttled():
    """Reports are 1/32 of the prompt apart, except when the work left grows."""
    scheduler = create_scheduler(
        max_num_batched_tokens=16, max_model_len=1024, enable_prefill_progress=True
    )
    request = create_requests(num_requests=1, num_tokens=640, max_tokens=2)[0]
    scheduler.add_request(request)

    def step() -> list[int | None]:
        outputs = scheduler.update_from_output(
            scheduler.schedule(),
            ModelRunnerOutput(req_ids=[request.request_id], sampled_token_ids=[[]]),
        )
        return [o.remaining_prefill_tokens for b in outputs.values() for o in b.outputs]

    assert [step() for _ in range(5)] == [[624], [], [592], [], [560]]

    scheduler.running.remove(request)
    scheduler._preempt_request(request, 0.0)
    assert [step() for _ in range(3)] == [[624], [], [592]]


def test_stale_first_token_carries_no_prefill_progress():
    """A first token delivered after a preemption must not report requeued work."""
    scheduler = create_scheduler(async_scheduling=True, enable_prefill_progress=True)
    request = create_requests(num_requests=1, num_tokens=64, max_tokens=2)[0]
    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()
    scheduler.running.remove(request)
    scheduler._preempt_request(request, 0.0)

    outputs = scheduler.update_from_output(
        scheduler_output,
        ModelRunnerOutput(req_ids=[request.request_id], sampled_token_ids=[[7]]),
    )
    [output] = outputs[request.client_index].outputs
    assert output.new_token_ids == [7]
    assert output.remaining_prefill_tokens is None


def test_standalone_prefill_progress_is_counted_in_packed_logprobs():
    """A progress-only output must still be part of the packed logprobs batch."""
    scheduler = create_scheduler(
        max_num_batched_tokens=16, max_model_len=256, enable_prefill_progress=True
    )
    decoding = create_requests(
        1,
        num_tokens=8,
        req_ids=["decoding"],
        sampling_params=SamplingParams(logprobs=0),
    )[0]
    prefilling = create_requests(1, num_tokens=64, req_ids=["prefilling"])[0]
    scheduler.add_request(decoding)
    scheduler.add_request(prefilling)

    outputs = scheduler.update_from_output(
        scheduler.schedule(),
        ModelRunnerOutput(
            req_ids=[decoding.request_id, prefilling.request_id],
            sampled_token_ids=[[7], []],
            logprobs=LogprobsLists(
                np.array([[7]], dtype=np.int32),
                np.array([[-0.1]], dtype=np.float32),
                np.array([1], dtype=np.int32),
            ),
        ),
    )

    client_outputs = outputs[decoding.client_index]
    assert [o.remaining_prefill_tokens for o in client_outputs.outputs] == [None, 56]
    assert client_outputs.packed_logprobs is not None
    assert client_outputs.packed_logprobs.cu_num_generated_tokens == [0, 1]


def test_update_from_output_routes_sampling_masks_by_request():
    """Each request receives the sampler row at its own batch index."""
    scheduler = create_scheduler()
    scheduler.return_sampling_mask = True
    requests = create_requests(num_requests=3, max_tokens=10)
    for req in requests:
        req.num_computed_tokens = req.num_tokens
        scheduler.requests[req.request_id] = req
        scheduler.running.append(req)
        req.status = RequestStatus.RUNNING

    scheduler_output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={req.request_id: 1 for req in requests},
        total_num_scheduled_tokens=3,
        scheduled_encoder_inputs={},
        scheduled_spec_decode_tokens={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )
    model_output = ModelRunnerOutput(
        req_ids=[req.request_id for req in requests],
        sampled_token_ids=[[1], [3], [4]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        sampling_masks=SamplingMaskLists(
            np.array([1, 2, 3, 4, 5, 6], dtype=np.int32), np.array([0, 2, 3, 6])
        ),
    )

    outputs = scheduler.update_from_output(scheduler_output, model_output)[0].outputs

    assert [out.request_id for out in outputs] == [req.request_id for req in requests]
    token_ids_per_output = []
    for out in outputs:
        assert out.new_sampling_mask is not None
        token_ids_per_output.append(out.new_sampling_mask.token_ids.tolist())
    assert token_ids_per_output == [
        [1, 2],
        [3],
        [4, 5, 6],
    ]
    for out in outputs:
        assert out.new_sampling_mask is not None
        assert out.new_sampling_mask.offsets is None


def test_update_from_output_routes_multi_position_sampling_masks():
    scheduler = create_scheduler()
    scheduler.return_sampling_mask = True
    requests = create_requests(num_requests=2, max_tokens=10)
    for req in requests:
        req.num_computed_tokens = req.num_tokens
        scheduler.requests[req.request_id] = req
        scheduler.running.append(req)
        req.status = RequestStatus.RUNNING

    scheduler_output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={req.request_id: 1 for req in requests},
        total_num_scheduled_tokens=2,
        scheduled_encoder_inputs={},
        scheduled_spec_decode_tokens={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )
    model_output = ModelRunnerOutput(
        req_ids=[req.request_id for req in requests],
        sampled_token_ids=[[1, 2], [3, 4, 5]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        sampling_masks=SamplingMaskLists(
            token_ids=np.array([1, 6, 2, 3, 7, 8, 4, 5, 9], dtype=np.int32),
            offsets=np.array([0, 2, 3, 6, 7, 9]),
            cu_num_generated_tokens=[0, 2, 5],
        ),
    )

    outputs = scheduler.update_from_output(scheduler_output, model_output)[0].outputs

    nested_lists_per_output = []
    for out in outputs:
        assert out.new_sampling_mask is not None
        nested_lists_per_output.append(out.new_sampling_mask.to_nested_list())
    assert nested_lists_per_output == [
        [[1, 6], [2]],
        [[3, 7, 8], [4], [5, 9]],
    ]


def test_stop_via_update_from_output():
    """Test stopping behavior through update_from_output."""
    scheduler = create_scheduler(num_speculative_tokens=1)

    # Test case 1: Stop on EOS token
    requests = create_requests(num_requests=2, max_tokens=10)
    for req in requests:
        req.num_computed_tokens = req.num_tokens
        scheduler.requests[req.request_id] = req
        scheduler.running.append(req)
        req.status = RequestStatus.RUNNING

    scheduler_output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={requests[0].request_id: 1, requests[1].request_id: 2},
        total_num_scheduled_tokens=3,
        scheduled_encoder_inputs={},
        scheduled_spec_decode_tokens={
            requests[0].request_id: [],
            requests[1].request_id: [10],
        },
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )

    model_output = ModelRunnerOutput(
        req_ids=[req.request_id for req in requests],
        sampled_token_ids=[
            [EOS_TOKEN_ID],
            [10, 11],
        ],  # First request hits EOS, second continues
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    scheduler.update_from_output(scheduler_output, model_output)

    # Verify first request stopped, second continues
    assert len(scheduler.running) == 1
    assert scheduler.running[0].request_id == requests[1].request_id
    assert requests[0].status == RequestStatus.FINISHED_STOPPED
    assert requests[0].request_id in scheduler.finished_req_ids
    assert list(requests[0].output_token_ids) == [EOS_TOKEN_ID]
    assert list(requests[1].output_token_ids) == [10, 11]

    # Test case 2: Stop on custom stop token
    scheduler = create_scheduler(num_speculative_tokens=2)
    requests = create_requests(num_requests=2, max_tokens=10, stop_token_ids=[42, 43])
    for req in requests:
        req.num_computed_tokens = req.num_tokens
        scheduler.requests[req.request_id] = req
        scheduler.running.append(req)
        req.status = RequestStatus.RUNNING

    scheduler_output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={requests[0].request_id: 3, requests[1].request_id: 2},
        total_num_scheduled_tokens=5,
        scheduled_encoder_inputs={},
        scheduled_spec_decode_tokens={
            requests[0].request_id: [10, 42],
            requests[1].request_id: [13],
        },
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )

    model_output = ModelRunnerOutput(
        req_ids=[req.request_id for req in requests],
        sampled_token_ids=[[10, 42, 12], [13, 14]],  # First request hits stop token
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    scheduler.update_from_output(scheduler_output, model_output)

    # Verify first request stopped on custom token
    assert len(scheduler.running) == 1
    assert scheduler.running[0].request_id == requests[1].request_id
    assert requests[0].status == RequestStatus.FINISHED_STOPPED
    assert requests[0].stop_reason == 42
    assert requests[0].request_id in scheduler.finished_req_ids
    assert list(requests[0].output_token_ids) == [10, 42]
    assert list(requests[1].output_token_ids) == [13, 14]

    # Test case 3: Stop on max tokens
    scheduler = create_scheduler(num_speculative_tokens=2)
    requests = create_requests(num_requests=2, max_tokens=2)
    for req in requests:
        req.num_computed_tokens = req.num_tokens
        scheduler.requests[req.request_id] = req
        scheduler.running.append(req)
        req.status = RequestStatus.RUNNING

    scheduler_output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={requests[0].request_id: 3, requests[1].request_id: 1},
        total_num_scheduled_tokens=4,
        scheduled_encoder_inputs={},
        scheduled_spec_decode_tokens={
            requests[0].request_id: [10, 11],
            requests[1].request_id: [],
        },
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )

    model_output = ModelRunnerOutput(
        req_ids=[req.request_id for req in requests],
        sampled_token_ids=[[10, 11, 12], [13]],  # First request exceeds max_tokens
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    scheduler.update_from_output(scheduler_output, model_output)

    # Verify first request stopped due to length
    assert len(scheduler.running) == 1
    assert scheduler.running[0].request_id == requests[1].request_id
    assert requests[0].status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert requests[0].request_id in scheduler.finished_req_ids
    assert list(requests[0].output_token_ids) == [10, 11]  # Truncated to max_tokens
    assert list(requests[1].output_token_ids) == [13]

    # Test case 4: Ignore EOS flag
    scheduler = create_scheduler(num_speculative_tokens=2)
    requests = create_requests(num_requests=1, max_tokens=10, ignore_eos=True)
    requests[0].num_computed_tokens = requests[0].num_tokens
    scheduler.requests[requests[0].request_id] = requests[0]
    scheduler.running.append(requests[0])

    scheduler_output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={requests[0].request_id: 3},
        total_num_scheduled_tokens=3,
        scheduled_encoder_inputs={},
        scheduled_spec_decode_tokens={requests[0].request_id: [EOS_TOKEN_ID, 10]},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )

    model_output = ModelRunnerOutput(
        req_ids=[requests[0].request_id],
        sampled_token_ids=[[EOS_TOKEN_ID, 10, 11]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    scheduler.update_from_output(scheduler_output, model_output)

    # Verify request continues past EOS
    assert len(scheduler.running) == 1
    assert not requests[0].is_finished()
    assert list(requests[0].output_token_ids) == [EOS_TOKEN_ID, 10, 11]


def test_check_stop_min_tokens():
    """Test that sampled stop tokens still finish under min_tokens."""
    from vllm.v1.core.sched.utils import check_stop

    # Test case 1: regular tokens below min_tokens should keep running.
    sampling_params = SamplingParams(
        ignore_eos=False,
        max_tokens=20,
        min_tokens=5,
    )
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    request = Request(
        request_id="0",
        prompt_token_ids=[0, 1, 2],
        sampling_params=sampling_params,
        pooling_params=None,
    )
    request.append_output_token_ids([10, 11, 12])

    result = check_stop(request, max_model_len=100)
    assert result is False, "Should not stop when num_output_tokens<min_tokens"

    # Test case 2: if EOS is sampled, it should stop even below min_tokens.
    request_eos = Request(
        request_id="eos",
        prompt_token_ids=[0, 1, 2],
        sampling_params=sampling_params,
        pooling_params=None,
    )
    request_eos.append_output_token_ids([10, 11, EOS_TOKEN_ID])
    result = check_stop(request_eos, max_model_len=100)
    assert result is True, "Sampled EOS should stop even below min_tokens"
    assert request_eos.status == RequestStatus.FINISHED_STOPPED

    # Test case 3: ignore_eos should still prevent EOS-based stopping.
    sampling_params_ignore_eos = SamplingParams(
        ignore_eos=True,
        max_tokens=20,
        min_tokens=5,
    )
    sampling_params_ignore_eos.update_from_generation_config({}, EOS_TOKEN_ID)
    request_ignore_eos = Request(
        request_id="ignore-eos",
        prompt_token_ids=[0, 1, 2],
        sampling_params=sampling_params_ignore_eos,
        pooling_params=None,
    )
    request_ignore_eos.append_output_token_ids([EOS_TOKEN_ID])
    result = check_stop(request_ignore_eos, max_model_len=100)
    assert result is False, "ignore_eos should still suppress EOS stopping"

    # Test case 4: min_tokens = 0 should follow normal stopping logic.
    sampling_params_no_min = SamplingParams(
        ignore_eos=False,
        max_tokens=20,
        min_tokens=0,
    )
    sampling_params_no_min.update_from_generation_config({}, EOS_TOKEN_ID)
    request_no_min = Request(
        request_id="1",
        prompt_token_ids=[0, 1, 2],
        sampling_params=sampling_params_no_min,
        pooling_params=None,
    )
    request_no_min.append_output_token_ids([10, EOS_TOKEN_ID])

    result = check_stop(request_no_min, max_model_len=100)
    assert result is True, "Should stop on EOS when min_tokens=0"
    assert request_no_min.status == RequestStatus.FINISHED_STOPPED

    # Test case 5: if a stop token is sampled, it should stop immediately.
    sampling_params_stop = SamplingParams(
        ignore_eos=False,
        max_tokens=20,
        min_tokens=5,
        stop_token_ids=[42],
    )
    sampling_params_stop.update_from_generation_config({}, EOS_TOKEN_ID)
    request_stop = Request(
        request_id="2",
        prompt_token_ids=[0, 1, 2],
        sampling_params=sampling_params_stop,
        pooling_params=None,
    )
    request_stop.append_output_token_ids([10, 11, 42])
    result = check_stop(request_stop, max_model_len=100)
    assert result is True, "Sampled stop tokens should stop even below min_tokens"
    assert request_stop.status == RequestStatus.FINISHED_STOPPED
    assert request_stop.stop_reason == 42


def test_check_stop_length_cap_below_min_tokens():
    """Length caps must finish a request even below min_tokens.

    Guards against requests hanging forever when min_tokens cannot be
    satisfied: min_tokens only defers EOS/stop tokens, so a request that
    reaches max_model_len (or a max_tokens clamped below min_tokens) must
    still finish as FINISHED_LENGTH_CAPPED instead of spinning in the
    scheduler with zero new tokens to schedule.
    """
    from vllm.v1.core.sched.utils import check_stop

    # Reaching max_model_len below min_tokens must stop the request.
    sampling_params = SamplingParams(
        ignore_eos=True,
        max_tokens=500,
        min_tokens=500,
    )
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    request = Request(
        request_id="0",
        prompt_token_ids=[0, 1, 2],
        sampling_params=sampling_params,
        pooling_params=None,
    )
    # 7 output tokens: num_tokens == 10 == max_model_len, min_tokens unmet.
    request.append_output_token_ids([10, 11, 12, 13, 14, 15, 16])

    result = check_stop(request, max_model_len=10)
    assert result is True, "Should stop at max_model_len even below min_tokens"
    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED

    # Reaching max_tokens below min_tokens must stop the request. This can
    # happen when max_tokens is clamped to the context window after
    # SamplingParams validation (e.g. max_tokens=None on a long prompt).
    sampling_params_capped = SamplingParams(
        ignore_eos=True,
        max_tokens=500,
        min_tokens=500,
    )
    sampling_params_capped.max_tokens = 3
    sampling_params_capped.update_from_generation_config({}, EOS_TOKEN_ID)
    request_capped = Request(
        request_id="1",
        prompt_token_ids=[0, 1, 2],
        sampling_params=sampling_params_capped,
        pooling_params=None,
    )
    request_capped.append_output_token_ids([10, 11, 12])

    result = check_stop(request_capped, max_model_len=100)
    assert result is True, "Should stop at max_tokens even below min_tokens"
    assert request_capped.status == RequestStatus.FINISHED_LENGTH_CAPPED


@pytest.mark.parametrize(
    "enable_prefix_caching, prompt_logprobs",
    [
        (False, None),
        (True, 5),
    ],
)
def test_schedule_concurrent_batches(
    enable_prefix_caching: bool, prompt_logprobs: int | None
):
    scheduler = create_scheduler(
        max_num_batched_tokens=1024,
        max_num_seqs=2,
        enable_prefix_caching=enable_prefix_caching,
    )
    requests = create_requests(
        num_requests=2,
        num_tokens=512,
        prompt_logprobs=prompt_logprobs,
    )

    # Schedule the first request.
    scheduler.add_request(requests[0])
    scheduler_output0 = scheduler.schedule()
    assert len(scheduler_output0.scheduled_new_reqs) == 1
    assert scheduler_output0.num_scheduled_tokens[requests[0].request_id] == 512

    # The first request is still running, so only schedule the second request.
    scheduler.add_request(requests[1])
    scheduler_output1 = scheduler.schedule()
    assert len(scheduler_output1.scheduled_new_reqs) == 1
    assert scheduler_output1.num_scheduled_tokens[requests[1].request_id] == 512

    # Model output of the first request.
    model_runner_output = ModelRunnerOutput(
        req_ids=[requests[0].request_id],
        sampled_token_ids=[[0]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(scheduler_output0, model_runner_output)

    # Schedule the next step.
    # The first request can be scheduled again while the second
    # request is still running.
    scheduler_output2 = scheduler.schedule()
    assert scheduler_output2.num_scheduled_tokens[requests[0].request_id] == 1

    # Model output of the second request.
    model_runner_output = ModelRunnerOutput(
        req_ids=[requests[1].request_id],
        sampled_token_ids=[[0]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(scheduler_output1, model_runner_output)


@pytest.mark.parametrize(("max_tokens", "waits"), [(4, True), (1, False)])
def test_full_sequence_admission_covers_the_first_decode_step(max_tokens, waits):
    """Admission counts the first spec decode step, so a request whose step
    needs a block the pool lacks waits instead of being preempted after its
    prefill runs. A request that finishes with its prefill has no such step."""
    scheduler = create_scheduler(
        block_size=16,
        num_blocks=7,  # Six usable blocks after the null block.
        max_num_batched_tokens=64,
        max_model_len=96,
        enable_prefix_caching=False,
        num_speculative_tokens=3,
    )

    def step():
        output = scheduler.schedule()
        req_ids = list(output.num_scheduled_tokens)
        sampled = [
            scheduler.requests[req_id].num_computed_tokens
            >= scheduler.requests[req_id].num_tokens
            for req_id in req_ids
        ]
        scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=[[7] if s else [] for s in sampled],
            ),
        )
        scheduler.update_draft_token_ids(
            DraftTokenIds(req_ids, [[7, 7, 7] if s else [] for s in sampled])
        )

    # Two decodes take two blocks each and keep room in their last block.
    for request in create_requests(
        num_requests=2, num_tokens=17, max_tokens=12, req_ids=["d0", "d1"]
    ):
        scheduler.add_request(request)
    while any(
        r.num_computed_tokens < r.num_prompt_tokens for r in scheduler.requests.values()
    ):
        step()

    [request] = create_requests(
        num_requests=1, num_tokens=30, max_tokens=max_tokens, req_ids=["v"]
    )
    scheduler.add_request(request)
    step()
    assert (request in scheduler.waiting) is waits
    for _ in range(100):
        if not scheduler.requests:
            break
        step()

    assert not scheduler.requests
    assert request.num_preemptions == 0


@pytest.mark.parametrize(("num_tokens", "admitted"), [(29, True), (30, False)])
def test_full_sequence_admission_keeps_lookahead_without_a_decode_step(
    num_tokens, admitted
):
    """The last prefill chunk allocates the lookahead even when it ends the
    request, so a chunked prompt is admitted only if both fit."""
    model_config = ModelConfig(
        model="Qwen/Qwen3-Next-80B-A3B-Instruct",
        max_model_len=128,
        skip_tokenizer_init=True,
    )
    scheduler = create_scheduler(
        model=model_config.model,
        max_model_len=128,
        max_num_batched_tokens=20,
        block_size=16,
        num_blocks=3,  # 32 usable slots after the null block.
        speculative_config=SpeculativeConfig(
            method="mtp",
            num_speculative_tokens=3,
            target_model_config=model_config,
            target_parallel_config=ParallelConfig(),
        ),
    )
    assert scheduler.num_lookahead_tokens == 3
    [request] = create_requests(num_requests=1, num_tokens=num_tokens, max_tokens=1)
    scheduler.add_request(request)

    output = scheduler.schedule()
    if not admitted:
        assert not output.num_scheduled_tokens
        return
    assert output.num_scheduled_tokens == {request.request_id: 20}
    _model_output(scheduler, output, [[]])
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {request.request_id: num_tokens - 20}
    _model_output(scheduler, output, [[7]])
    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED


@pytest.mark.parametrize("enable_chunked_prefill", [True, False])
def test_schedule_order(enable_chunked_prefill: bool):
    scheduler = create_scheduler(
        max_num_batched_tokens=1024,
        max_num_seqs=3,
        enable_chunked_prefill=enable_chunked_prefill,
    )

    # long requests
    requests = create_requests(num_requests=2, num_tokens=800, req_ids=["1", "2"])
    # short requests
    requests += create_requests(num_requests=2, num_tokens=10, req_ids=["3", "4"])

    for request in requests:
        scheduler.add_request(request)

    scheduler_output1 = scheduler.schedule()

    if enable_chunked_prefill:
        # When enable chunked prefill, long requests will be chunked.
        assert len(scheduler_output1.scheduled_new_reqs) == 2
    else:
        # When disable chunked prefill, should not skip the long requests,
        # and scheduling subsequent short requests in advance,
        # even though there is still token budgets remaining.
        assert len(scheduler_output1.scheduled_new_reqs) == 1


def test_preempt_during_execution():
    # NOTE(woosuk): The actual number of available blocks is 10 instead of 11
    # because block 0 is reserved as the null block.
    scheduler = create_scheduler(
        max_num_batched_tokens=100,
        block_size=16,
        num_blocks=11,
        enable_prefix_caching=False,
    )
    requests = create_requests(num_requests=2, num_tokens=80, block_size=16)

    # Schedule the first request.
    scheduler.add_request(requests[0])
    scheduler_output0 = scheduler.schedule()
    assert len(scheduler_output0.num_scheduled_tokens) == 1
    assert len(scheduler_output0.scheduled_new_reqs[0].block_ids[0]) == 5

    # Schedule the second request while the first request is still running.
    # This scenario can occur in certain cases, when max_concurrent_batches > 1
    # (e.g., when pipeline parallelism is used).
    scheduler.add_request(requests[1])
    scheduler_output1 = scheduler.schedule()
    assert len(scheduler_output1.num_scheduled_tokens) == 1
    assert len(scheduler_output1.scheduled_new_reqs[0].block_ids[0]) == 5

    # Get the output of the first request.
    model_runner_output0 = ModelRunnerOutput(
        req_ids=[requests[0].request_id],
        sampled_token_ids=[[0]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(scheduler_output0, model_runner_output0)

    # Schedule the first request again. This will cause the preemption
    # of the second request because the KV cache is full.
    _ = scheduler.schedule()
    assert len(scheduler.running) == 1
    assert scheduler.running[0] == requests[0]
    assert requests[1].status == RequestStatus.PREEMPTED

    model_runner_output1 = ModelRunnerOutput(
        req_ids=[requests[1].request_id],
        sampled_token_ids=[[42]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(scheduler_output1, model_runner_output1)

    # The second request (that is preempted) should be updated with the
    # sampled token id.
    assert len(requests[1].output_token_ids) == 1
    assert requests[1].output_token_ids[0] == 42


def test_pending_hisparse_block_frees_defer_preemption(monkeypatch):
    """Pending block frees must stall rather than preempt its owning request."""
    scheduler = create_scheduler(enable_prefix_caching=False)
    request = create_requests(num_requests=1, num_tokens=16, block_size=16)[0]
    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()
    scheduler.update_from_output(
        scheduler_output,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[0]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )

    monkeypatch.setattr(
        scheduler.kv_cache_manager, "allocate_slots", Mock(return_value=None)
    )
    coordinator = _bind_hisparse_connector(scheduler)
    monkeypatch.setattr(
        scheduler.connector, "build_connector_meta", Mock(return_value=None)
    )
    monkeypatch.setattr(
        coordinator,
        "has_pending_block_frees",
        Mock(return_value=True),
    )

    deferred_output = scheduler.schedule()

    assert not deferred_output.num_scheduled_tokens
    assert scheduler.running == [request]
    assert request.status == RequestStatus.RUNNING
    assert request.num_preemptions == 0


def test_prefix_cache_query_not_inflated_by_connector_defer():
    """The GPU prefix-cache query is recorded at admission, so a request the
    connector defers several times is counted once, not once per retry."""
    num_defers_before_matching = 3
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        use_kv_connector=mock_kv(
            matched_tokens=0,
            is_async=False,
            num_defers_before_matching=num_defers_before_matching,
        ),
    )
    request = create_requests(num_requests=1, num_tokens=32, block_size=16)[0]
    scheduler.add_request(request)

    # Each deferred step re-runs the lookup but records nothing.
    for _ in range(num_defers_before_matching):
        assert not scheduler.schedule().scheduled_new_reqs

    output = scheduler.schedule()
    assert any(r.req_id == request.request_id for r in output.scheduled_new_reqs)

    stats = scheduler.kv_cache_manager.prefix_cache_stats
    assert stats is not None
    assert stats.requests == 1
    assert stats.queries == request.num_tokens


def test_preemption_re_records_prefix_cache_query():
    """A preempted request re-enters the lookup on resume, so its recomputation
    is counted again into the preempted stats."""
    scheduler = create_scheduler(enable_prefix_caching=True)
    request = create_requests(num_requests=1)[0]
    scheduler.add_request(request)

    scheduler_output = scheduler.schedule()
    stats = scheduler.kv_cache_manager.prefix_cache_stats
    assert stats is not None
    assert (stats.requests, stats.preempted_requests) == (1, 0)

    scheduler.running.remove(request)
    scheduler._preempt_request(request, 0.0)
    assert request.status == RequestStatus.PREEMPTED

    scheduler.update_from_output(
        scheduler_output,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[1000]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    assert request.num_stale_output_tokens == 0
    stats = scheduler.kv_cache_manager.prefix_cache_stats
    assert stats is not None

    scheduler.schedule()
    assert request.status == RequestStatus.RUNNING
    assert stats.preempted_requests == 1


def test_preemption_of_aborted_request_is_counted():
    """A request preempted and then aborted is still counted once."""
    # 10 usable blocks: two 80-token requests fill them, so the second request
    # is preempted when the first one needs a new block.
    scheduler = create_scheduler(
        max_num_batched_tokens=100,
        block_size=16,
        num_blocks=11,
        enable_prefix_caching=False,
    )
    first, second = create_requests(num_requests=2, num_tokens=80, block_size=16)
    scheduler.add_request(first)
    first_output = scheduler.schedule()
    scheduler.add_request(second)
    scheduler.schedule()
    scheduler.update_from_output(
        first_output,
        ModelRunnerOutput(
            req_ids=[first.request_id],
            sampled_token_ids=[[0]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    preempting_output = scheduler.schedule()
    assert second.status == RequestStatus.PREEMPTED
    scheduler.finish_requests(
        [first.request_id, second.request_id], RequestStatus.FINISHED_ABORTED
    )
    # A step with no request outputs still carries the stats.
    engine_core_outputs = scheduler.update_from_output(
        preempting_output,
        ModelRunnerOutput(
            req_ids=[],
            sampled_token_ids=[],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    eco = next(iter(engine_core_outputs.values()))
    assert not eco.outputs

    assert eco.scheduler_stats is not None
    assert eco.scheduler_stats.num_preempted_reqs == 1

    next_stats = scheduler.make_stats()
    assert next_stats is not None
    assert next_stats.num_preempted_reqs == 0


def test_preemption_processes_stale_aux_output():
    scheduler = create_scheduler(enable_prefix_caching=True)
    request = create_requests(num_requests=1)[0]
    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()
    scheduler.running.remove(request)
    scheduler.aux_output_connector = Mock()
    scheduler._preempt_request(request, 0.0)
    scheduler.aux_output_connector.request_finished.assert_called_once_with(request)

    scheduler.update_from_output(
        scheduler_output,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[1000]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )

    scheduler.aux_output_connector.take_output.assert_called_once_with(request, None)


def test_prefix_cache_stats_not_recorded_when_caching_disabled():
    """With prefix caching off there is no local lookup, so admitting a request
    records no phantom miss."""
    scheduler = create_scheduler(enable_prefix_caching=False)
    for request in create_requests(num_requests=2):
        scheduler.add_request(request)

    scheduler.schedule()

    stats = scheduler.kv_cache_manager.prefix_cache_stats
    assert stats is not None
    assert (stats.requests, stats.queries, stats.hits) == (0, 0, 0)


def test_prefix_cache_stats_counted_once_for_retried_then_scheduled_request():
    """A real cache hit rejected once by allocate_slots and admitted on the next
    step is counted exactly once, hits included."""
    block_size = 16
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        enable_chunked_prefill=False,
        block_size=block_size,
    )

    # Seed the cache so the next request with the same prompt hits it.
    seed = create_requests(
        num_requests=1,
        num_tokens=block_size * 2,
        max_tokens=2,
        same_prompt=True,
        block_size=block_size,
        req_ids=["seed"],
    )[0]
    scheduler.add_request(seed)
    _step_until_done(
        scheduler,
        scheduler.schedule(),
        ModelRunnerOutput(
            req_ids=["seed"],
            sampled_token_ids=[[1000]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )

    # The seeding step swapped in a fresh accumulator, so re-read it; the
    # retried request must be the only thing recorded from here on.
    stats = scheduler.kv_cache_manager.prefix_cache_stats
    assert stats is not None
    assert (stats.requests, stats.queries, stats.hits) == (0, 0, 0)

    retried = create_requests(
        num_requests=1,
        num_tokens=block_size * 3,
        max_tokens=1,
        same_prompt=True,
        block_size=block_size,
        req_ids=["retried"],
    )[0]
    scheduler.add_request(retried)

    # Reject the first allocation attempt, then delegate to the real one.
    orig_allocate_slots = scheduler.kv_cache_manager.allocate_slots
    allocate_results: list = []

    def spy_allocate_slots(*args, **kwargs):
        result = None if not allocate_results else orig_allocate_slots(*args, **kwargs)
        allocate_results.append(result)
        return result

    scheduler.kv_cache_manager.allocate_slots = (  # type: ignore[method-assign]
        spy_allocate_slots
    )

    assert not scheduler.schedule().scheduled_new_reqs
    assert (stats.requests, stats.queries, stats.hits) == (0, 0, 0)

    assert "retried" in scheduler.schedule().num_scheduled_tokens
    assert allocate_results[0] is None and allocate_results[1] is not None
    assert (stats.requests, stats.queries, stats.hits) == (
        1,
        retried.num_tokens,
        block_size * 2,
    )


def test_scheduler_reset_prefix_cache():
    scheduler = create_scheduler(enable_prefix_caching=True)
    scheduler.aux_output_connector = Mock(wraps=_aux_output_connector(scheduler))
    requests = create_requests(num_requests=10)
    for request in requests:
        scheduler.add_request(request)

    # Initial scheduling, requests should be at the running state now
    _ = scheduler.schedule()

    # Verify requests moved from waiting to running
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == len(requests)
    for i, request in enumerate(requests):
        assert scheduler.running[i] == request

    # Reset prefix cache should fail since there are still running requests
    # and they are taking KV cache
    assert not scheduler.reset_prefix_cache()
    scheduler.aux_output_connector.reset.assert_not_called()

    # Pause completes pending model outputs before the caller resets the scheduler.
    for request in requests:
        request.num_in_flight_tokens = 0

    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    scheduler.aux_output_connector.reset.assert_called_once_with(clear_dropped=True)

    # Verify requests moved from running to waiting
    assert len(scheduler.waiting) == len(requests)
    assert len(scheduler.running) == 0

    for i, request in enumerate(requests):
        assert list(scheduler.waiting)[i] == request


@pytest.mark.parametrize("reset_successful", [False, True])
def test_aux_output_reset_follows_kv_reset_result(reset_successful: bool):
    scheduler = create_scheduler(enable_prefix_caching=True)
    scheduler.aux_output_connector = Mock()
    scheduler.kv_cache_manager.reset_prefix_cache = Mock(  # type: ignore[method-assign]
        return_value=reset_successful
    )

    assert scheduler.reset_prefix_cache() is reset_successful
    assert scheduler.aux_output_connector.reset.call_count == int(reset_successful)


def test_kv_cache_release_after_keep_pause_preserves_requests():
    """A completed keep pause permits release and recomputation of live requests."""
    scheduler = create_scheduler(max_num_seqs=1, enable_prefix_caching=True)
    running, waiting = create_requests(num_requests=2)
    for request in (running, waiting):
        scheduler.add_request(request)
    scheduler_output = scheduler.schedule()
    scheduler.update_from_output(
        scheduler_output,
        ModelRunnerOutput(
            req_ids=[running.request_id],
            sampled_token_ids=[[1]],
        ),
    )
    assert scheduler.kv_cache_manager.get_block_ids(running.request_id)[0]

    core = object.__new__(EngineCore)
    core._checkpoint_state = CheckpointState.RUNNING
    core._kv_cache_reclaimable = False
    core.scheduler = scheduler
    core.vllm_config = scheduler.vllm_config
    core.model_executor = Mock(is_sleeping=False)
    core.mm_receiver_cache = None
    core.batch_queue = None

    assert core.pause_scheduler(mode="keep", clear_cache=False) is None
    assert scheduler.running == [running]
    assert list(scheduler.waiting) == [waiting]
    assert not scheduler.has_requests()

    core.release_kv_cache_memory()

    core.model_executor.discard.assert_called_once_with(("kv_cache",))
    assert scheduler.requests == {
        request.request_id: request for request in (running, waiting)
    }
    assert not scheduler.running
    assert list(scheduler.waiting) == [running, waiting]
    assert running.status == RequestStatus.PREEMPTED
    assert running.num_computed_tokens == 0
    assert list(running.output_token_ids) == [1]
    assert not scheduler.kv_cache_manager.get_block_ids(running.request_id)[0]
    assert scheduler.schedule().total_num_scheduled_tokens == 0

    assert core.wake_up(tags=["kv_cache"])
    resumed = scheduler.schedule()
    assert resumed.num_scheduled_tokens == {running.request_id: running.num_tokens}


@pytest.mark.parametrize("extensible", [True, False])
def test_pause_that_clears_the_kv_cache_lets_weight_updates_borrow_it(extensible):
    """Workers learn that their extensible KV cache holds nothing to keep from
    a pause that cleared it until the resume, and only then."""
    from types import SimpleNamespace

    core = object.__new__(EngineCore)
    core._checkpoint_state = CheckpointState.RUNNING
    core._kv_cache_reclaimable = False
    core.scheduler = create_scheduler()
    core.vllm_config = core.scheduler.vllm_config
    core.mm_receiver_cache = None
    core.batch_queue = None
    core.model_executor = Mock(
        is_sleeping=False,
        vllm_config=SimpleNamespace(
            cache_config=SimpleNamespace(enable_extensible_kv_cache=extensible)
        ),
    )
    rpc = core.model_executor.collective_rpc

    def reclaimable_calls() -> list[bool]:
        return [
            call.kwargs["args"][0]
            for call in rpc.call_args_list
            if call.args == ("set_kv_cache_reclaimable",)
        ]

    core.pause_scheduler(mode="keep", clear_cache=False)
    core.resume_scheduler()
    assert reclaimable_calls() == []

    core.pause_scheduler(mode="abort", clear_cache=True)
    core.pause_scheduler(mode="abort", clear_cache=True)
    core.resume_scheduler()
    assert reclaimable_calls() == ([True, False] if extensible else [])


@pytest.mark.parametrize(
    "sleeping_tags",
    [{"weights", "kv_cache"}, {"weights"}, {"kv_cache"}],
    ids=["full-sleep", "weights-only", "kv-only-or-repeated-release"],
)
def test_kv_cache_release_rejects_nonresident_memory(sleeping_tags):
    """Reject release without resetting caches or discarding more memory."""
    core = object.__new__(EngineCore)
    core.scheduler = create_scheduler()
    core.scheduler.set_pause_state(PauseState.PAUSED_ALL)
    core.batch_queue = None
    core._reset_caches = Mock()  # type: ignore[method-assign]
    core.model_executor = object.__new__(UniProcExecutor)
    core.model_executor.sleeping_tags = sleeping_tags.copy()
    core.model_executor.collective_rpc = Mock()

    with pytest.raises(
        RuntimeError, match="requires all executor memory to be resident"
    ):
        core.release_kv_cache_memory()

    core._reset_caches.assert_not_called()
    core.model_executor.collective_rpc.assert_not_called()
    assert core.model_executor.sleeping_tags == sleeping_tags


def test_reset_connector_cache_no_connector_is_no_op_success():
    """`reset_connector_cache` must return True when no connector is
    configured.

    Without this, `reset_prefix_cache(reset_connector=True)` returns
    `False` on every engine that doesn't have a KV connector configured —
    even when the local prefix cache reset succeeded — and any caller that
    interprets the return value as "did the reset I asked for succeed?"
    sees a spurious failure.
    """
    scheduler = create_scheduler(enable_prefix_caching=True)
    assert scheduler.connector is None

    # No-connector reset is treated as success.
    assert scheduler.reset_connector_cache() is True

    # End-to-end: reset_prefix_cache(reset_connector=True) on an idle
    # scheduler succeeds with or without a connector.
    assert scheduler.reset_prefix_cache(reset_connector=True) is True


@pytest.mark.parametrize(("method", "max_num_reqs"), [("dflash", 4), ("dspark", 5)])
def test_block_drafters_cap_requests_instead_of_draft_slots(
    tmp_path, method, max_num_reqs
):
    (tmp_path / "config.json").write_text(
        '{"architectures": ["OPTForCausalLM"], "model_type": "opt"}'
    )
    base = create_scheduler(
        model=str(tmp_path),
        max_num_batched_tokens=20,
        num_speculative_tokens=4,
        skip_tokenizer_init=True,
    )
    # DFlash/DSpark need a resolvable draft model, so switch the ngram config in
    # place and redo the config step. DSpark then has 4 lookahead tokens, not 5.
    vllm_config = base.vllm_config
    object.__setattr__(vllm_config.speculative_config, "method", method)
    object.__setattr__(
        vllm_config.speculative_config,
        "draft_model_config",
        SimpleNamespace(hf_config=SimpleNamespace(), architectures=[]),
    )
    vllm_config._set_max_num_scheduled_tokens()
    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=base.kv_cache_config,
        structured_output_manager=base.structured_output_manager,
        block_size=base.block_size,
    )
    for request in create_requests(num_requests=8, num_tokens=2):
        scheduler.add_request(request)

    # Admission stops at 20 // num_lookahead_tokens, and no draft slots are
    # charged: each admitted prompt is scheduled in full.
    assert scheduler.schedule().num_scheduled_tokens == {
        str(i): 2 for i in range(max_num_reqs)
    }


# Note - these test cases mirror some of those in test_rejection_sampler.py
@pytest.mark.parametrize(
    "spec_tokens,output_tokens,expected,accepted_per_req",
    [
        ([[1, 2, 3]], [[1, 2, 3, 4]], (1, 3, 3, [1, 1, 1]), [3]),  # perfect
        ([[1, 2, 3]], [[1, 5]], (1, 3, 1, [1, 0, 0]), [1]),  # early mismatch
        (
            [[1, 2], [3]],
            [[1, 2, 5], [3, 4]],
            (2, 3, 3, [2, 1]),
            [2, 1],
        ),  # multiple sequences
        ([[1]], [[1, 2]], (1, 1, 1, [1]), [1]),  # single token sequence
        ([[]], [[5]], (0, 0, 0, [0]), [0]),  # no draft
        (
            [[1, 2, 3], [4, 5, 6]],
            [[1, 2, 7], [4, 8]],
            (2, 6, 3, [2, 1, 0]),
            [2, 1],
        ),  # multiple mismatches
    ],
)
def test_schedule_spec_decoding_stats(
    spec_tokens, output_tokens, expected, accepted_per_req
):
    """Test scheduling behavior with speculative decoding.

    This test verifies that:
    1. Speculated tokens get scheduled correctly
    2. The aggregate SpecDecodingStats count draft and accepted tokens
    3. Each engine output reports the accepted count for that request.
    """
    num_spec_tokens = max(1, max(len(t) for t in spec_tokens))
    scheduler = create_scheduler(
        num_speculative_tokens=num_spec_tokens,
        per_request_spec_decode_metrics="summary",
    )
    requests = create_requests(num_requests=len(spec_tokens), num_tokens=1)
    req_ids = []
    for request in requests:
        scheduler.add_request(request)
        req_ids.append(request.request_id)

    # Schedule a decode, which will also draft speculative tokens
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == len(requests)
    assert output.total_num_scheduled_tokens == len(requests)
    for i in range(len(requests)):
        req_id = requests[i].request_id
        assert output.num_scheduled_tokens[req_id] == 1
        assert req_id not in output.scheduled_spec_decode_tokens

    model_runner_output = ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[0] for _ in range(len(requests))],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    engine_core_outputs = scheduler.update_from_output(output, model_runner_output)
    draft_token_ids = DraftTokenIds(req_ids, spec_tokens)
    scheduler.update_draft_token_ids(draft_token_ids)

    for i in range(len(requests)):
        running_req = scheduler.running[i]
        # The prompt token
        assert running_req.num_computed_tokens == 1
        # The prompt token and the sampled token
        assert running_req.num_tokens == 2
        # The prompt token, the sampled token, and the speculated tokens
        assert running_req.num_tokens_with_spec == 2 + len(spec_tokens[i])

    # No draft or accepted tokens counted yet
    if engine_core_outputs:
        scheduler_stats = engine_core_outputs[0].scheduler_stats
        assert scheduler_stats is not None
        assert scheduler_stats.spec_decoding_stats is None

    # Schedule the speculated tokens for validation
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 0
    # The sampled token and speculated tokens
    assert output.total_num_scheduled_tokens == len(requests) + sum(
        len(ids) for ids in spec_tokens
    )
    for i in range(len(requests)):
        req_id = requests[i].request_id
        assert output.num_scheduled_tokens[req_id] == 1 + len(spec_tokens[i])
        if spec_tokens[i]:
            assert len(output.scheduled_spec_decode_tokens[req_id]) == len(
                spec_tokens[i]
            )
        else:
            assert req_id not in output.scheduled_spec_decode_tokens

    model_runner_output = ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=output_tokens,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    engine_core_outputs = scheduler.update_from_output(output, model_runner_output)

    scheduler_stats = (
        engine_core_outputs[0].scheduler_stats if engine_core_outputs else None
    )
    if expected[0] == 0:
        assert scheduler_stats is not None
        assert scheduler_stats.spec_decoding_stats is None
    else:
        assert scheduler_stats is not None
        assert scheduler_stats.spec_decoding_stats is not None
        stats = scheduler_stats.spec_decoding_stats
        assert stats.num_drafts == expected[0]
        assert stats.num_draft_tokens == expected[1]
        assert stats.num_accepted_tokens == expected[2]
        assert stats.num_accepted_tokens_per_pos == expected[3]

    # Each output carries only the counts verified for its own request.
    for i, out in enumerate(engine_core_outputs[0].outputs):
        assert out.request_id == req_ids[i]
        stats = out.spec_decode_stats
        assert isinstance(stats, SpecDecodeOutputStats)
        assert stats.num_spec_tokens == num_spec_tokens
        assert not stats.detailed
        if spec_tokens[i]:
            k = len(spec_tokens[i])
            assert stats.steps == [(k, accepted_per_req[i], k)]
        else:
            assert stats.steps == []


def _run_spec_verify_steps(
    scheduler, rounds, num_drafted_per_round=None, num_verified_per_round=None
):
    """Drive prefill + one draft/verify step per round for a single request.

    `rounds` is a list of `(spec_token_ids, output_token_ids)` -- one verify
    step each. `num_drafted_per_round` and `num_verified_per_round`
    optionally set the drafted and verified draft counts the model runner
    reports.
    Returns the emitted outputs, starting with prefill.
    """
    [req] = create_requests(num_requests=1, num_tokens=1)
    scheduler.add_request(req)
    rid = req.request_id

    def _mk_output(sampled, num_drafted=None, num_verified=None):
        return ModelRunnerOutput(
            req_ids=[rid],
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            num_drafted_tokens_per_req=None if num_drafted is None else [num_drafted],
            num_verified_tokens_per_req=(
                None if num_verified is None else [num_verified]
            ),
        )

    # Prefill: sample one token.
    outputs = scheduler.update_from_output(scheduler.schedule(), _mk_output([[0]]))[
        0
    ].outputs
    drafted = num_drafted_per_round or [None] * len(rounds)
    verified = num_verified_per_round or [None] * len(rounds)
    for (spec, out), num_drafted, num_verified in zip(rounds, drafted, verified):
        scheduler.update_draft_token_ids(DraftTokenIds([rid], [spec]))
        output = scheduler.schedule()
        model_output = _mk_output([out], num_drafted, num_verified)
        updates = scheduler.update_from_output(output, model_output)
        if updates:
            outputs.extend(updates[0].outputs)
    return outputs


@pytest.mark.parametrize(
    "drafted_per_step, verified_per_step", [(None, None), ([3, 3, 2], [3, 2, 1])]
)
def test_per_request_spec_decode_detailed_records_per_step(
    drafted_per_step, verified_per_step
):
    scheduler = create_scheduler(
        num_speculative_tokens=3,
        per_request_spec_decode_metrics="detailed",
    )
    # Three verify steps for one request; num_accepted = len(output) - 1, so the
    # outputs below accept 3, 1, then 0 drafts across the steps. The model
    # runner reports how many draft tokens the drafter proposed and how many
    # of them it verified.
    prefill, *outputs = _run_spec_verify_steps(
        scheduler,
        [
            ([1, 2, 3], [1, 2, 3, 4]),  # accept 3
            ([5, 6, 7], [5, 8]),  # accept 1
            ([9, 10, 11], [12]),  # accept 0
        ],
        num_drafted_per_round=drafted_per_step,
        num_verified_per_round=verified_per_step,
    )
    assert isinstance(prefill.spec_decode_stats, SpecDecodeOutputStats)
    assert prefill.spec_decode_stats.steps == []
    for output, drafted, verified, accepted in zip(
        outputs,
        drafted_per_step or [3, 3, 3],
        verified_per_step or [3, 3, 3],
        [3, 1, 0],
        strict=True,
    ):
        stats = output.spec_decode_stats
        assert isinstance(stats, SpecDecodeOutputStats) and stats.detailed
        assert stats.steps == [(drafted, accepted, verified)]


def test_per_request_spec_decode_preserves_verification_without_output():
    scheduler = create_scheduler(
        num_speculative_tokens=2, per_request_spec_decode_metrics="detailed"
    )
    scheduler.num_sampled_tokens_per_step = 0  # diffusion has no bonus token
    prefill, emitted = _run_spec_verify_steps(scheduler, [([1, 2], []), ([3], [3])])
    assert isinstance(prefill.spec_decode_stats, SpecDecodeOutputStats)
    assert prefill.spec_decode_stats.steps == []
    assert isinstance(emitted.spec_decode_stats, SpecDecodeOutputStats)
    assert emitted.spec_decode_stats.steps == [(2, 0, 2), (1, 1, 1)]


def test_spec_decode_stats_keep_batch_after_empty_draft():
    # A request whose drafter proposed no draft tokens (e.g. ngram_gpu without
    # a match) must not reset the stats of other requests in the batch.
    scheduler = create_scheduler(
        async_scheduling=True, num_speculative_tokens=2, speculative_method="ngram_gpu"
    )
    requests = create_requests(num_requests=2, num_tokens=1)
    req_ids = [req.request_id for req in requests]
    for req in requests:
        scheduler.add_request(req)

    def _mk_output(sampled, num_drafted=None):
        return ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled,
            num_drafted_tokens_per_req=num_drafted,
            num_verified_tokens_per_req=num_drafted,
        )

    scheduler.update_from_output(scheduler.schedule(), _mk_output([[0], [0]]))
    # Async scheduling schedules placeholder draft slots for both requests.
    output = scheduler.schedule()
    model_output = _mk_output([[1, 9], [5]], num_drafted=[2, 0])
    engine_outputs = scheduler.update_from_output(output, model_output)

    scheduler_stats = engine_outputs[0].scheduler_stats
    assert scheduler_stats is not None
    stats = scheduler_stats.spec_decoding_stats
    assert stats is not None
    assert stats.num_drafts == 2
    assert stats.num_draft_tokens == 2
    assert stats.num_verified_tokens == 2
    assert stats.num_accepted_tokens == 1


def test_per_request_spec_decode_acceptance_disabled_by_default():
    scheduler = create_scheduler(num_speculative_tokens=3)
    assert scheduler.spec_decode_metrics_level == "none"
    outputs = _run_spec_verify_steps(scheduler, [([1, 2, 3], [1, 2, 3, 4])])
    assert all(output.spec_decode_stats is None for output in outputs)


def test_spec_decoding_stats_empty_output():
    """Test that spec decoding stats handle empty output tokens gracefully.

    This is a regression test for a bug where empty sampled_token_ids
    would cause num_accepted = len([]) - 1 = -1, leading to a
    ValueError when incrementing a Prometheus counter with a negative value.
    """
    num_spec_tokens = 3
    scheduler = create_scheduler(num_speculative_tokens=num_spec_tokens)
    requests = create_requests(num_requests=1, num_tokens=1)
    request = requests[0]
    req_id = request.request_id

    scheduler.add_request(request)

    # Initial schedule (prefill)
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 1

    # Complete the prefill with a sampled token
    model_runner_output = ModelRunnerOutput(
        req_ids=[req_id],
        sampled_token_ids=[[0]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_runner_output)

    # Add draft tokens for speculation
    draft_token_ids = DraftTokenIds([req_id], [[1, 2, 3]])
    scheduler.update_draft_token_ids(draft_token_ids)

    # Schedule the speculated tokens for validation
    output = scheduler.schedule()
    assert req_id in output.scheduled_spec_decode_tokens
    assert len(output.scheduled_spec_decode_tokens[req_id]) == 3

    # Simulate empty output tokens (e.g., due to request abortion or error)
    # This would previously cause num_accepted = -1 and crash
    model_runner_output = ModelRunnerOutput(
        req_ids=[req_id],
        sampled_token_ids=[[]],  # Empty output tokens
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    # This should not raise an error
    engine_core_outputs = scheduler.update_from_output(output, model_runner_output)

    # Spec decoding stats should be None since no tokens were generated
    scheduler_stats = (
        engine_core_outputs[0].scheduler_stats if engine_core_outputs else None
    )
    assert scheduler_stats is None or scheduler_stats.spec_decoding_stats is None


def test_no_spec_tokens_scheduled_for_prefill_chunks():
    """Test that draft tokens are ignored for prefill chunk requests.

    When a request is being prefilled in chunks (chunked prefill), draft tokens
    from `update_draft_token_ids` should be ignored until the prefill is complete.

    The bug manifests when:
    - A prefill chunk is scheduled
    - Draft tokens are provided via update_draft_token_ids
    - The next schedule has enough budget to include spec tokens

    Without the fix, spec tokens would incorrectly be scheduled with the
    remaining prefill tokens. With the fix, draft tokens are ignored for
    prefill chunks.
    """
    num_spec_tokens = 3
    # Use budget of 50, with 80 token prompt:
    # - First chunk: 50 tokens
    # - Second chunk: 30 remaining + potentially 3 spec tokens = 33
    # Without fix: num_scheduled_spec_tokens = 33 + 50 - 80 = 3 (BUG!)
    # With fix: spec_token_ids cleared, so no spec tokens scheduled
    scheduler = create_scheduler(
        num_speculative_tokens=num_spec_tokens,
        max_num_batched_tokens=50,
        enable_chunked_prefill=True,
    )
    requests = create_requests(num_requests=1, num_tokens=80)
    req = requests[0]
    scheduler.add_request(req)

    # First schedule - prefill chunk (50 of 80 tokens)
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 1
    assert output.num_scheduled_tokens[req.request_id] == 50

    # Update from output (no sampled token since still prefilling)
    model_runner_output = ModelRunnerOutput(
        req_ids=[req.request_id],
        sampled_token_ids=[[]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_runner_output)

    # Provide draft tokens while request is still in prefill.
    # The fix ensures these are ignored for prefill chunks.
    draft_token_ids = DraftTokenIds([req.request_id], [[1, 2, 3]])
    scheduler.update_draft_token_ids(draft_token_ids)

    # Second schedule - remaining 30 tokens of prefill
    output = scheduler.schedule()
    # KEY ASSERTION: Should schedule exactly the remaining 30 prefill tokens,
    # NOT 33 (30 + 3 spec). Without the fix, this would be 33.
    assert output.num_scheduled_tokens[req.request_id] == 30, (
        f"Expected 30 tokens (remaining prefill only), "
        f"got {output.num_scheduled_tokens[req.request_id]}. "
        "Spec tokens should not be scheduled with prefill chunks."
    )
    # No spec tokens should be in the output
    assert req.request_id not in output.scheduled_spec_decode_tokens, (
        "Spec tokens should not be scheduled with prefill chunks"
    )

    # Update from output with a sampled token (prefill complete)
    model_runner_output = ModelRunnerOutput(
        req_ids=[req.request_id],
        sampled_token_ids=[[42]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_runner_output)

    # Now provide draft tokens - should be accepted since prefill is complete
    draft_token_ids = DraftTokenIds([req.request_id], [[1, 2, 3]])
    scheduler.update_draft_token_ids(draft_token_ids)

    # spec_token_ids SHOULD be set after prefill is complete
    assert req.spec_token_ids == [1, 2, 3], (
        f"spec_token_ids should be set after prefill, got {req.spec_token_ids}"
    )

    # Third schedule - decode phase with spec tokens
    output = scheduler.schedule()
    # 1 new token + 3 spec tokens = 4
    assert output.num_scheduled_tokens[req.request_id] == 4
    assert req.request_id in output.scheduled_spec_decode_tokens
    assert len(output.scheduled_spec_decode_tokens[req.request_id]) == num_spec_tokens


def _model_output(scheduler, output, sampled):
    """Feed `sampled` (per-request list) back to the scheduler."""
    req_ids = list(output.num_scheduled_tokens.keys())
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )


def test_spec_decode_padding_first_decode_step():
    """A request taking its first decode step (whole prompt already computed via
    a prefix-cache hit) is padded with placeholder (-1) spec tokens so it enters
    the worker with the same 1 + num_spec_tokens shape as the other speculative
    decodes, keeping the batch uniform.
    """
    num_spec = 3
    scheduler = create_scheduler(
        num_speculative_tokens=num_spec,
        enable_prefix_caching=True,
        block_size=16,
    )
    # Two identical 33-token prompts: 2 full blocks (32 tokens) get cached, so a
    # second identical request hits num_computed == num_prompt_tokens - 1.
    r1, r2 = create_requests(
        num_requests=2, num_tokens=33, same_prompt=True, max_tokens=16
    )

    # Drive r1 through prefill so its prompt blocks are cached, then give it real
    # drafts so it is a running speculative decode (1 + num_spec shape).
    scheduler.add_request(r1)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens[r1.request_id] == 33
    _model_output(scheduler, out, [[100]])
    scheduler.update_draft_token_ids(DraftTokenIds([r1.request_id], [[1, 2, 3]]))

    # r2 arrives; its whole prompt is a prefix-cache hit -> first decode step.
    scheduler.add_request(r2)
    out = scheduler.schedule()

    # r1 verifies its real drafts.
    assert out.scheduled_spec_decode_tokens[r1.request_id] == [1, 2, 3]
    # r2 is padded to the 1 + num_spec shape with placeholder (-1) drafts.
    assert out.num_scheduled_tokens[r2.request_id] == 1 + num_spec
    assert out.scheduled_spec_decode_tokens[r2.request_id] == [-1] * num_spec


def test_spec_decode_padding_resumed_request_without_running_requests():
    """Pad a synchronously resumed request even without local running work."""
    num_spec = 3
    scheduler = create_scheduler(
        num_speculative_tokens=num_spec,
        use_kv_connector=mock_kv(matched_tokens=32, is_async=False),
    )
    (resumed,) = create_requests(num_requests=1, num_tokens=33, max_tokens=16)

    scheduler.add_request(resumed)
    out = scheduler.schedule()

    assert out.num_scheduled_tokens[resumed.request_id] == 1 + num_spec
    assert out.scheduled_spec_decode_tokens[resumed.request_id] == [-1] * num_spec


def test_spec_decode_padding_skipped_for_diffusion():
    """Diffusion spec tokens are the fixed-size denoising canvas, not
    rejectable drafts: a first-decode-step request must keep its 1-token span
    instead of being padded to 1 + num_spec_tokens, which would overflow the
    canvas.
    """
    num_spec = 3
    scheduler = create_scheduler(
        num_speculative_tokens=num_spec,
        enable_prefix_caching=True,
        block_size=16,
    )
    # Diffusion schedulers initialize this to 0 (model_config.is_diffusion).
    scheduler.num_sampled_tokens_per_step = 0
    r1, r2 = create_requests(
        num_requests=2, num_tokens=33, same_prompt=True, max_tokens=16
    )

    scheduler.add_request(r1)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens[r1.request_id] == 33
    _model_output(scheduler, out, [[100]])
    scheduler.update_draft_token_ids(DraftTokenIds([r1.request_id], [[1, 2, 3]]))

    # r2 arrives; its whole prompt is a prefix-cache hit -> needs exactly
    # 1 token while r1 is a running speculative decode.
    scheduler.add_request(r2)
    out = scheduler.schedule()

    assert out.scheduled_spec_decode_tokens[r1.request_id] == [1, 2, 3]
    # r2 keeps its true 1-token span; no placeholder drafts are attached.
    assert out.num_scheduled_tokens[r2.request_id] == 1
    assert r2.request_id not in out.scheduled_spec_decode_tokens


@pytest.mark.parametrize("aligned_tokens", [1, 2, 3])
def test_spec_decode_padding_dropped_when_recurrent_alignment_clips(
    aligned_tokens: int,
):
    """A clipped padded request must drop its padding, not shorten it.

    The sampler derives a request's row window from its draft count, so a
    padded request that keeps fewer than 1 + num_spec query rows would select
    the preceding request's hidden states.
    """
    num_spec = 3
    scheduler = create_scheduler(
        num_speculative_tokens=num_spec,
        enable_prefix_caching=True,
        block_size=16,
    )
    r1, r2 = create_requests(
        num_requests=2, num_tokens=33, same_prompt=True, max_tokens=16
    )

    scheduler.add_request(r1)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens[r1.request_id] == 33
    _model_output(scheduler, out, [[100]])
    scheduler.update_draft_token_ids(DraftTokenIds([r1.request_id], [[1, 2, 3]]))

    # Model the recurrent align split that clips a padded 1+3 prompt tail at
    # the next cache boundary. The real QSA block size produces all three cases
    # depending on prompt length modulo four.
    scheduler.need_mamba_block_aligned_split = True
    original_split = scheduler._mamba_block_aligned_split

    def align_prompt_tail(request, num_new_tokens, *args):
        if request is r2:
            return aligned_tokens
        return original_split(request, num_new_tokens, *args)

    scheduler._mamba_block_aligned_split = (  # type: ignore[method-assign]
        align_prompt_tail
    )
    scheduler.add_request(r2)
    out = scheduler.schedule()

    assert out.scheduled_spec_decode_tokens[r1.request_id] == [1, 2, 3]
    assert out.num_scheduled_tokens[r2.request_id] == 1
    assert r2.request_id not in out.scheduled_spec_decode_tokens


def test_spec_decode_padding_skipped_with_prefill_in_batch():
    """Padding is skipped when the batch contains a prefill chunk: the batch is
    already mixed/non-uniform, so padding a new decode request buys nothing.
    """
    num_spec = 3
    scheduler = create_scheduler(
        num_speculative_tokens=num_spec,
        enable_prefix_caching=True,
        block_size=16,
        max_num_batched_tokens=64,
    )
    # r_warm + r_candidate share a prompt so r_candidate gets a full prefix hit.
    r_warm, r_candidate = create_requests(
        num_requests=2, num_tokens=33, same_prompt=True, max_tokens=1
    )
    # r_long has a different, long prompt that prefills over multiple chunks.
    (r_long,) = create_requests(num_requests=1, num_tokens=100, max_tokens=16)

    # Warm the prefix cache with r_warm's prompt (it finishes; blocks stay cached).
    scheduler.add_request(r_warm)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens[r_warm.request_id] == 33
    _model_output(scheduler, out, [[100]])
    assert r_warm.request_id in scheduler.finished_req_ids

    # Start r_long; after one chunk it remains a prefill chunk in the running queue.
    scheduler.add_request(r_long)
    out = scheduler.schedule()
    _model_output(scheduler, out, [[]])  # still prefilling, no sampled token
    assert r_long.is_prefill_chunk

    # r_candidate arrives (prefix-cache hit -> first decode step) alongside the
    # in-flight prefill chunk.
    scheduler.add_request(r_candidate)
    out = scheduler.schedule()

    # The batch has a prefill chunk, so r_candidate is NOT padded.
    assert r_long.request_id in out.num_scheduled_tokens
    assert out.num_scheduled_tokens[r_candidate.request_id] == 1
    assert r_candidate.request_id not in out.scheduled_spec_decode_tokens


def test_scheduler_stats_waiting_queues():
    """Test that scheduler stats correctly report capacity-bound and blocked
    waiting requests."""
    # Create scheduler with limited capacity so we can have waiting requests
    scheduler = create_scheduler(max_num_batched_tokens=100)

    # Create requests: some will be scheduled, some will wait on capacity,
    # and some will be blocked by constraints
    all_requests = create_requests(num_requests=5, num_tokens=50)

    # Add 3 requests - only 2 can be scheduled (2 * 50 = 100 tokens)
    # The 3rd will remain in waiting queue (capacity constraint)
    for request in all_requests[:3]:
        scheduler.add_request(request)

    # Add 2 more that are blocked on grammar compilation
    for request in all_requests[3:]:
        request.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
        scheduler.add_request(request)

    # Schedule - this will schedule 2 requests, leaving 1 in waiting
    output = scheduler.schedule()

    # Verify: 2 scheduled, 1 still waiting on capacity, 2 blocked by constraints
    assert len(output.scheduled_new_reqs) == 2
    assert len(scheduler.waiting) == 3
    assert len(scheduler.deferred_waiting) == 2

    # Call update_from_output() to get frontend-facing stat
    scheduled_req_ids = list(output.num_scheduled_tokens.keys())
    model_runner_output = ModelRunnerOutput(
        req_ids=scheduled_req_ids,
        sampled_token_ids=[[1]] * len(scheduled_req_ids),
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    engine_core_outputs = scheduler.update_from_output(output, model_runner_output)
    assert engine_core_outputs and len(engine_core_outputs) > 0
    stats = engine_core_outputs[0].scheduler_stats
    assert stats is not None

    # Verify stats match queue lengths after scheduling
    assert stats.num_running_reqs == 2  # 2 were scheduled
    assert stats.num_waiting_reqs == 1  # 1 waiting on capacity
    assert stats.num_skipped_waiting_reqs == 2  # 2 blocked by constraints


def _assert_right_scheduler_output(
    output: SchedulerOutput,
    num_requests: int,
    expected_num_scheduled_tokens: int,
):
    """Check if SchedulerOutput is correct after remote KV cache hit."""
    # We should inject the kv_connector_metadata.
    kv_connector_metadata = output.kv_connector_metadata
    assert isinstance(kv_connector_metadata, MockKVConnectorMetadata)
    assert len(kv_connector_metadata.requests) == num_requests

    # Only num_tokens - matched_num_new_tokens should be scheduled.
    for _, num_scheduled_tokens in output.num_scheduled_tokens.items():
        assert num_scheduled_tokens == expected_num_scheduled_tokens


def _assert_right_kv_cache_manager(
    scheduler: Scheduler,
    requests: list[Request],
    num_tokens: int,
    block_size: int,
    num_requests: int,
    num_total_blocks: int,
):
    """Check whether KVCacheManager is correct after allocate."""
    manager = scheduler.kv_cache_manager
    expected_blocks = num_tokens // block_size
    for req in requests:
        blocks = manager.get_blocks(req.request_id)
        assert (
            len(blocks.get_block_ids()[0]) == len(req.block_hashes) == expected_blocks
        )
        assert blocks.get_num_hashed_blocks_per_group() == (expected_blocks,)

    assert (
        manager.get_num_free_blocks()
        == num_total_blocks - num_requests * expected_blocks
    )


def _step_until_done(
    scheduler: Scheduler,
    output: SchedulerOutput,
    model_runner_output: ModelRunnerOutput,
):
    """Loop over schedule(), update_from_output() until finished."""
    all_finished = False
    _ = scheduler.update_from_output(output, model_runner_output)
    while not all_finished:
        # Schedule + a few iterations until stopping.
        output = scheduler.schedule()
        assert len(scheduler.running)
        for _, num_scheduled_tokens in output.num_scheduled_tokens.items():
            # We should be in the decode phase now.
            assert num_scheduled_tokens == 1
        if scheduler.connector is not None:
            kv_connector_metadata = output.kv_connector_metadata
            assert isinstance(
                kv_connector_metadata,
                (ExampleConnectorMetadata, MockKVConnectorMetadata),
            )
            assert len(kv_connector_metadata.requests) == 0
        if scheduler.ec_connector is not None:
            ec_connector_metadata = output.ec_connector_metadata
            assert isinstance(ec_connector_metadata, ECExampleConnectorMetadata)
            assert len(ec_connector_metadata.mm_datas) == 0
        ecos = scheduler.update_from_output(output, model_runner_output)[0]
        all_done = True
        for eco in ecos.outputs:
            if eco.finish_reason is None:
                all_done = False
        all_finished = all_done


def _num_waiting_requests(scheduler: Scheduler) -> int:
    return len(scheduler.waiting) + len(scheduler.kv_holding_waiting)


def _step_until_kv_transfer_finished(scheduler: Scheduler, req_ids: list[str]):
    """Cycle requests through a KV transfer cycle."""
    # Requests should first transition to WAITING_FOR_REMOTE_KVS
    output = scheduler.schedule()
    assert _num_waiting_requests(scheduler) == len(req_ids)
    assert len(scheduler.running) == 0
    assert len(output.scheduled_new_reqs) == 0
    for req in scheduler.requests.values():
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    # No model execution yet
    EMPTY_OUTPUT = ModelRunnerOutput(
        req_ids=[],
        sampled_token_ids=[],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    initial_ecos = scheduler.update_from_output(output, EMPTY_OUTPUT)

    # Simulate KV transfer completion using KVConnectorOutput.finished_recving
    output = scheduler.schedule()
    assert _num_waiting_requests(scheduler) == len(req_ids)
    assert len(scheduler.running) == 0

    MODEL_RUNNER_OUTPUT = ModelRunnerOutput(
        req_ids=[],
        sampled_token_ids=[],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        kv_connector_output=KVConnectorOutput(finished_recving=req_ids),
    )
    scheduler.update_from_output(output, MODEL_RUNNER_OUTPUT)
    for req_id in req_ids:
        assert req_id in scheduler.finished_recving_kv_req_ids

    return initial_ecos


def _runner_output(
    req_ids: list[str], finished_recving: set[str] | None = None
) -> ModelRunnerOutput:
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[1] for _ in req_ids],
        kv_connector_output=KVConnectorOutput(finished_recving=finished_recving),
    )


@pytest.mark.parametrize("pause_state", [PauseState.PAUSED_NEW, PauseState.PAUSED_ALL])
@pytest.mark.parametrize("load", ["in-flight", "done", "promoted"])
def test_clearing_pause_drains_async_kv_loads(load: str, pause_state: PauseState):
    """The drain of a pause that clears the KV cache must finish async loads and,
    under PAUSED_NEW (mode="wait"), their requests; keep blockless queued requests
    queued; and leave no blocks behind, so the post-drain cache reset succeeds."""
    block_size = 16
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        use_kv_connector=mock_kv(matched_tokens=2 * block_size, is_async=True),
        block_size=block_size,
    )
    loading, queued = create_requests(
        num_requests=2,
        num_tokens=3 * block_size,
        max_tokens=2,
        block_size=block_size,
        req_ids=["loading", "queued"],
    )
    scheduler.add_request(loading)
    output = scheduler.schedule()
    assert loading.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    pending_recv = {"loading"}
    if load == "in-flight":
        scheduler.update_from_output(output, _runner_output([]))
    else:
        scheduler.update_from_output(output, _runner_output([], pending_recv))
        pending_recv = None
    if load == "promoted":
        assert scheduler._handle_blocked_waiting_request(loading)

    keep = pause_state == PauseState.PAUSED_ALL
    if keep:
        # A keep pause that does not clear the KV cache does not wait.
        scheduler.set_pause_state(pause_state)
        assert not scheduler.has_requests()
    scheduler.set_pause_state(pause_state, drain_kv_loads=True)
    scheduler.add_request(queued)

    num_steps = 0
    while scheduler.has_requests():
        num_steps += 1
        assert num_steps <= 4, "pause drain did not finish"
        output = scheduler.schedule()
        assert set(output.num_scheduled_tokens) <= (set() if keep else {"loading"})
        scheduler.update_from_output(
            output, _runner_output(list(output.num_scheduled_tokens), pending_recv)
        )
        pending_recv = None

    # What pause runs once drained; it raises if the load still holds blocks.
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    if keep:
        assert loading.status == RequestStatus.PREEMPTED
    else:
        assert loading.status == RequestStatus.FINISHED_LENGTH_CAPPED
        assert loading.request_id not in scheduler.requests
    kept = [loading, queued] if keep else [queued]
    assert list(scheduler.waiting) == kept
    assert queued.status == RequestStatus.WAITING
    assert not scheduler.deferred_waiting
    assert not scheduler._parked_reserved_blocks

    # The kept requests look their KV up again.
    scheduler.set_pause_state(PauseState.UNPAUSED)
    scheduler.schedule()
    assert all(r.status == RequestStatus.WAITING_FOR_REMOTE_KVS for r in kept)


def test_pause_new_ignores_streaming_session_waiting_for_input():
    """A session idle in WAITING_FOR_STREAMING_REQ cannot progress, so it must
    not keep a PAUSED_NEW drain from completing."""
    stop_token = 7
    scheduler = create_scheduler()
    (session,) = create_requests(
        num_requests=1, num_tokens=4, stop_token_ids=[stop_token], req_ids=["s"]
    )
    session.resumable = True
    scheduler.add_request(session)
    output = scheduler.schedule()
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(req_ids=["s"], sampled_token_ids=[[stop_token]]),
    )
    assert session in scheduler.kv_holding_waiting

    scheduler.set_pause_state(PauseState.PAUSED_NEW)
    assert scheduler.get_num_unfinished_requests() == 0


@pytest.mark.parametrize(
    ("load_modes", "expected_has_sync_loads"),
    [
        ((True,), False),
        ((False,), True),
        ((True, False), True),
    ],
)
@pytest.mark.skip_global_cleanup
def test_has_sync_kv_loads(
    load_modes: tuple[bool, ...],
    expected_has_sync_loads: bool,
    tmp_path,
):
    (tmp_path / "config.json").write_text(
        '{"architectures": ["OPTForCausalLM"], "model_type": "opt"}'
    )
    block_size = 16
    scheduler = create_scheduler(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        use_kv_connector=mock_kv(matched_tokens=block_size, is_async=False),
        block_size=block_size,
    )
    requests = create_requests(
        num_requests=len(load_modes),
        num_tokens=block_size * 2,
        block_size=block_size,
    )
    for request in requests:
        scheduler.add_request(request)

    assert scheduler.connector is not None
    scheduler.connector.get_num_new_matched_tokens = (  # type: ignore[method-assign]
        Mock(side_effect=[(block_size, is_async) for is_async in load_modes])
    )

    output = scheduler.schedule()

    assert output.has_sync_kv_loads is expected_has_sync_loads


@pytest.mark.parametrize("suffix_scoring", [False, True])
def test_kv_connector_honors_skip_reading_prefix_cache(suffix_scoring):
    """External hits cannot skip rows required by prompt scoring."""
    BLOCK_SIZE = 16
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        use_kv_connector=mock_kv(matched_tokens=BLOCK_SIZE * 2, is_async=False),
        block_size=BLOCK_SIZE,
    )
    scoring_params = (
        SamplingParams(
            prompt_logprob_token_ids=[[1]] * (BLOCK_SIZE * 3 - 1),
            prompt_logprob_start=BLOCK_SIZE,
            skip_reading_prefix_cache=False,
        )
        if suffix_scoring
        else SamplingParams(prompt_logprobs=1)
    )
    (plain,) = create_requests(1, num_tokens=BLOCK_SIZE * 4, req_ids=["plain"])
    (scoring,) = create_requests(
        1,
        num_tokens=BLOCK_SIZE * 4,
        req_ids=["scoring"],
        sampling_params=scoring_params,
    )
    admission = []
    assert scheduler.connector is not None
    scheduler.connector.on_new_request = (  # type: ignore[method-assign]
        lambda req: admission.append(req.skip_reading_external_kv)
    )
    scheduler.add_request(plain)
    scheduler.add_request(scoring)
    assert admission == [False, True]

    output = scheduler.schedule()
    assert output.num_scheduled_tokens[plain.request_id] == BLOCK_SIZE * 2
    # No external hit; suffix scoring still reuses the local blocks plain just
    # loaded, up to prompt_logprob_start.
    expected = BLOCK_SIZE * 3 if suffix_scoring else BLOCK_SIZE * 4
    assert output.num_scheduled_tokens[scoring.request_id] == expected


@pytest.mark.parametrize("is_async", [False, True])
def test_kv_connector_records_external_cache_hit_sources(monkeypatch, is_async):
    block_size = 16
    num_matched_tokens = 2 * block_size
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        use_kv_connector=mock_kv(
            matched_tokens=num_matched_tokens,
            is_async=is_async,
        ),
        block_size=block_size,
    )
    request = create_requests(
        num_requests=1,
        num_tokens=2 * num_matched_tokens,
        block_size=block_size,
    )[0]
    assert scheduler.connector is not None
    get_sources = Mock(
        return_value={CacheHitSource.P2P: block_size, CacheHitSource.HOST: block_size}
    )
    update_state = Mock(wraps=scheduler.connector.update_state_after_alloc)
    calls = Mock()
    calls.attach_mock(update_state, "allocated")
    calls.attach_mock(get_sources, "sources")
    monkeypatch.setattr(scheduler.connector, "update_state_after_alloc", update_state)
    monkeypatch.setattr(
        scheduler.connector, "get_external_cache_hit_sources", get_sources
    )

    scheduler.add_request(request)
    # A failed allocation is not an admission: nothing is attributed.
    with patch.object(scheduler.kv_cache_manager, "allocate_slots", return_value=None):
        scheduler.schedule()
    get_sources.assert_not_called()
    update_state.assert_not_called()

    scheduler.schedule()
    # Attribution runs once, after the connector has built its load plan.
    get_sources.assert_called_once_with(request, num_matched_tokens)
    assert [c[0] for c in calls.mock_calls] == ["allocated", "sources"]
    connector_stats = scheduler.connector_prefix_cache_stats
    assert connector_stats is not None
    assert connector_stats.hits == num_matched_tokens
    assert connector_stats.hits_by_source == {
        CacheHitSource.P2P: block_size,
        CacheHitSource.HOST: block_size,
    }

    if is_async:
        # Re-admission after the async load completes is not a new hit.
        scheduler.make_stats()
        _step_until_kv_transfer_finished(scheduler, [request.request_id])
        get_sources.assert_called_once()
        connector_stats = scheduler.connector_prefix_cache_stats
        assert connector_stats is not None
        assert connector_stats.hits_by_source == {}


@pytest.mark.parametrize("is_async", [False, True])
def test_kv_connector_basic(is_async: bool):
    """Test whether Scheduler with KVConnector schedules tokens, allocates
    memory, and cleans up requests as expected under normal operation.
    """
    # Setup Scheduler.
    BLOCK_SIZE = 16
    NUM_MATCHED_NEW_TOKENS = BLOCK_SIZE * 2
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        use_kv_connector=mock_kv(
            matched_tokens=NUM_MATCHED_NEW_TOKENS, is_async=is_async
        ),
        block_size=BLOCK_SIZE,
    )
    NUM_TOTAL_BLOCKS = scheduler.kv_cache_manager.get_num_free_blocks()

    ######################################################
    # FIRST SET OF REQUESTS - External Hit Only
    NUM_REQUESTS = 2
    NUM_TOKENS = NUM_MATCHED_NEW_TOKENS * 2
    MAX_TOKENS = 3
    requests = create_requests(
        num_requests=NUM_REQUESTS,
        num_tokens=NUM_TOKENS,
        max_tokens=MAX_TOKENS,
        block_size=BLOCK_SIZE,
    )
    req_ids = []
    for request in requests:
        scheduler.add_request(request)
        req_ids.append(request.request_id)

    if is_async:
        _step_until_kv_transfer_finished(scheduler, req_ids)

    MODEL_RUNNER_OUTPUT = ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[1000]] * len(req_ids),
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    # Ensure ScheduleOutput is correct.
    output = scheduler.schedule()
    _assert_right_scheduler_output(
        output=output,
        num_requests=NUM_REQUESTS,
        # Just the incremental tokens should be scheduled.
        expected_num_scheduled_tokens=NUM_TOKENS - NUM_MATCHED_NEW_TOKENS,
    )

    # Ensure KVCacheManager is correct.
    _assert_right_kv_cache_manager(
        scheduler, requests, NUM_TOKENS, BLOCK_SIZE, NUM_REQUESTS, NUM_TOTAL_BLOCKS
    )

    # Continue Generation until done.
    _step_until_done(scheduler, output, MODEL_RUNNER_OUTPUT)
    _ = scheduler.schedule()
    # Confirm we clean up the memory properly.
    assert scheduler.kv_cache_manager.get_num_free_blocks() == NUM_TOTAL_BLOCKS

    ######################################################
    # SECOND SET OF REQUESTS - Local And External Hit
    NUM_TOKENS_PREFIX = NUM_TOKENS
    # We will get a local prefix cache hit for the first
    # NUM_TOKENS_PREFIX tokens since they are used above.
    NUM_TOKENS = NUM_TOKENS_PREFIX * 2
    requests = create_requests(
        num_requests=NUM_REQUESTS,
        num_tokens=NUM_TOKENS,
        max_tokens=MAX_TOKENS,
        block_size=BLOCK_SIZE,
    )
    req_ids = []
    for request in requests:
        scheduler.add_request(request)
        req_ids.append(request.request_id)

    if is_async:
        _step_until_kv_transfer_finished(scheduler, req_ids)

    MODEL_RUNNER_OUTPUT = ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[1000]] * len(req_ids),
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    # We should get a local cache hit of NUM_TOKENS_PREFIX and
    # a remote KV cache hit of NUM_MATCHED_NEW_TOKENS.
    output = scheduler.schedule()
    _assert_right_scheduler_output(
        output=output,
        num_requests=NUM_REQUESTS,
        # Just the incremental tokens after local + remote cache hit.
        expected_num_scheduled_tokens=(
            NUM_TOKENS - NUM_TOKENS_PREFIX - NUM_MATCHED_NEW_TOKENS
        ),
    )

    # Ensure KVCacheManager is correct.
    _assert_right_kv_cache_manager(
        scheduler, requests, NUM_TOKENS, BLOCK_SIZE, NUM_REQUESTS, NUM_TOTAL_BLOCKS
    )

    # Continue Generation until done.
    _step_until_done(scheduler, output, MODEL_RUNNER_OUTPUT)
    _ = scheduler.schedule()
    # Confirm we clean up the memory properly.
    assert scheduler.kv_cache_manager.get_num_free_blocks() == NUM_TOTAL_BLOCKS


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("local_cache_hits", [False, True])
def test_external_prefix_cache_metrics(is_async: bool, local_cache_hits: bool):
    """Verify connector prefix cache metrics are updated
    correctly when the scheduler processes requests with KV connector hits.
    """
    BLOCK_SIZE = 16
    if local_cache_hits:
        NUM_MATCHED_NEW_TOKENS = BLOCK_SIZE * 2  # 32 tokens
        NUM_LOCAL_HITS = NUM_MATCHED_NEW_TOKENS * 2  # 64 tokens
        NUM_REQUESTS = 1
        NUM_TOKENS = NUM_LOCAL_HITS * 2  # 128 tokens
    else:
        NUM_MATCHED_NEW_TOKENS = 4
        NUM_LOCAL_HITS = 0
        NUM_REQUESTS = 2
        NUM_TOKENS = 8  # 8 tokens

    # Setup Scheduler.
    scheduler = create_scheduler(
        enable_prefix_caching=local_cache_hits,
        use_kv_connector=mock_kv(
            matched_tokens=NUM_MATCHED_NEW_TOKENS, is_async=is_async
        ),
        block_size=BLOCK_SIZE,
    )

    if local_cache_hits:
        # First, establish local cache by running a request to completion
        requests = create_requests(
            num_requests=1,
            num_tokens=NUM_LOCAL_HITS,
            max_tokens=2,
            block_size=BLOCK_SIZE,
        )
        req_ids = []
        for request in requests:
            scheduler.add_request(request)
            req_ids.append(request.request_id)

        if is_async:
            _step_until_kv_transfer_finished(scheduler, req_ids)

        # Run first request to completion to establish local cache
        output = scheduler.schedule()
        MODEL_RUNNER_OUTPUT = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[1000]] * len(req_ids),
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )
        _step_until_done(scheduler, output, MODEL_RUNNER_OUTPUT)
        _ = scheduler.schedule()

    # --- Prepare test requests ---
    MAX_TOKENS = 2
    requests = create_requests(
        num_requests=NUM_REQUESTS,
        num_tokens=NUM_TOKENS,
        max_tokens=MAX_TOKENS,
        block_size=BLOCK_SIZE,
    )
    req_ids = []
    for request in requests:
        scheduler.add_request(request)
        req_ids.append(request.request_id)

    initial_ecos = None
    if is_async:
        initial_ecos = _step_until_kv_transfer_finished(scheduler, req_ids)

    # --- Trigger scheduling and simulate model output ---
    output = scheduler.schedule()
    MODEL_RUNNER_OUTPUT = ModelRunnerOutput(
        req_ids=[r.request_id for r in requests],
        sampled_token_ids=[[1000]] * NUM_REQUESTS,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    # Update scheduler stats
    ecos = scheduler.update_from_output(output, MODEL_RUNNER_OUTPUT)

    # --- Assertions ---
    assert ecos is not None and len(ecos) > 0
    assert ecos[0].scheduler_stats is not None

    if local_cache_hits:
        # For async, local cache stats come from the first step
        if initial_ecos:
            local_stats = initial_ecos[0].scheduler_stats.prefix_cache_stats
        else:
            local_stats = ecos[0].scheduler_stats.prefix_cache_stats
        assert local_stats is not None
        assert local_stats.queries == NUM_TOKENS * NUM_REQUESTS
        assert local_stats.hits == NUM_LOCAL_HITS * NUM_REQUESTS

    if initial_ecos:
        external_stats = initial_ecos[0].scheduler_stats.connector_prefix_cache_stats
    else:
        external_stats = ecos[0].scheduler_stats.connector_prefix_cache_stats
    assert external_stats is not None

    assert external_stats.queries == (NUM_TOKENS - NUM_LOCAL_HITS) * NUM_REQUESTS
    assert external_stats.hits == NUM_MATCHED_NEW_TOKENS * NUM_REQUESTS
    assert external_stats.requests == NUM_REQUESTS
    assert external_stats.preempted_requests == 0


@pytest.mark.parametrize(
    "use_ec_connector, ec_role", [(False, None), (True, "ec_consumer")]
)
def test_kv_connector_unable_to_allocate(use_ec_connector, ec_role):
    """Test whether scheduler with KVConnector is able to handle
    unable to allocate (run out of blocks in allocate_slots().
    """
    # Setup Scheduler With Mock External Cache Hit.
    BLOCK_SIZE = 4
    NUM_BLOCKS = 10
    NUM_MATCHED_NEW_TOKENS = BLOCK_SIZE * 2
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        use_kv_connector=mock_kv(matched_tokens=NUM_MATCHED_NEW_TOKENS, is_async=False),
        block_size=BLOCK_SIZE,
        num_blocks=NUM_BLOCKS,
        # encoder connector should not affect test results
        use_ec_connector=use_ec_connector,
        ec_role=ec_role,
    )

    # Create two requests. The second request will not be able to
    # allocate slots because it will not have enough blocks.
    NUM_REQUESTS = 2
    NUM_TOKENS = (NUM_BLOCKS // 2 + 1) * BLOCK_SIZE
    MAX_TOKENS = 2
    requests = create_requests(
        num_requests=NUM_REQUESTS,
        num_tokens=NUM_TOKENS,
        max_tokens=MAX_TOKENS,
        block_size=BLOCK_SIZE,
    )
    req_ids = []
    for request in requests:
        scheduler.add_request(request)
        req_ids.append(request.request_id)

    MODEL_RUNNER_OUTPUT = ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[1000]] * len(req_ids),
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    # Just one request should be running.
    output = scheduler.schedule()
    _assert_right_scheduler_output(
        output,
        num_requests=1,
        expected_num_scheduled_tokens=NUM_TOKENS - NUM_MATCHED_NEW_TOKENS,
    )
    assert len(scheduler.running) == 1
    assert len(scheduler.waiting) == 1

    # All memory should be freed, with one request waiting.
    _step_until_done(scheduler, output, MODEL_RUNNER_OUTPUT)
    assert scheduler.kv_cache_manager.get_num_free_blocks() == NUM_BLOCKS - 1
    assert len(scheduler.running) == 0
    assert len(scheduler.waiting) == 1

    # Just one request should be running.
    output = scheduler.schedule()
    _assert_right_scheduler_output(
        output,
        num_requests=1,
        expected_num_scheduled_tokens=NUM_TOKENS - NUM_MATCHED_NEW_TOKENS,
    )
    assert len(scheduler.running) == 1
    assert len(scheduler.waiting) == 0

    # All memory should be freed, with no requests waiting / running.
    _step_until_done(scheduler, output, MODEL_RUNNER_OUTPUT)
    assert scheduler.kv_cache_manager.get_num_free_blocks() == NUM_BLOCKS - 1
    assert len(scheduler.running) == 0
    assert len(scheduler.waiting) == 0


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    "use_ec_connector, ec_role", [(False, None), (True, "ec_consumer")]
)
def test_kv_connector_handles_preemption(is_async, use_ec_connector, ec_role):
    """Test whether scheduler with KVConnector is able to handle
    unable to allocate (run out of blocks in allocate_slots().
    """
    # Setup Scheduler With Mock External Cache Hit.
    BLOCK_SIZE = 2
    # NOTE: there is 1 null block, so this is 6 blocks.
    NUM_BLOCKS = 7
    NUM_MATCHED_NEW_TOKENS = BLOCK_SIZE
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        use_kv_connector=mock_kv(
            matched_tokens=NUM_MATCHED_NEW_TOKENS, is_async=is_async
        ),
        block_size=BLOCK_SIZE,
        num_blocks=NUM_BLOCKS,
        # encoder connector should not affect test results
        use_ec_connector=use_ec_connector,
        ec_role=ec_role,
    )

    # Create two requests.
    # Both can be scheduled at first, but the second request
    # will be preempted and re-scheduled.
    NUM_REQUESTS = 2
    NUM_TOKENS = BLOCK_SIZE * 2 + 1
    MAX_TOKENS = BLOCK_SIZE * 2
    requests = create_requests(
        num_requests=NUM_REQUESTS,
        num_tokens=NUM_TOKENS,
        max_tokens=MAX_TOKENS,
        block_size=BLOCK_SIZE,
    )
    req_ids = []
    for request in requests:
        scheduler.add_request(request)
        req_ids.append(request.request_id)

    MODEL_RUNNER_OUTPUT = ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[1000]] * len(req_ids),
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    # All can be scheduled - 1st token.
    output = scheduler.schedule()
    if is_async:
        assert _num_waiting_requests(scheduler) == 2
        assert scheduler.running == []
        _step_until_kv_transfer_finished(scheduler, req_ids)
        output = scheduler.schedule()

    _assert_right_scheduler_output(
        output,
        # 2 remote kv cache hits.
        num_requests=2,
        expected_num_scheduled_tokens=NUM_TOKENS - NUM_MATCHED_NEW_TOKENS,
    )
    assert len(scheduler.running) == 2
    _ = scheduler.update_from_output(output, MODEL_RUNNER_OUTPUT)

    # All can be scheduled - 2nd token.
    output = scheduler.schedule()
    _assert_right_scheduler_output(
        output,
        # no connector_metadata
        num_requests=0,
        expected_num_scheduled_tokens=1,
    )
    assert len(scheduler.running) == 2
    _ = scheduler.update_from_output(output, MODEL_RUNNER_OUTPUT)

    # This will generate a new block and cause a preemption - 3rd token.
    output = scheduler.schedule()
    _assert_right_scheduler_output(
        output,
        # no connector_metadata
        num_requests=0,
        expected_num_scheduled_tokens=1,
    )
    assert len(scheduler.running) == 1
    assert len(scheduler.waiting) == 1
    _ = scheduler.update_from_output(output, MODEL_RUNNER_OUTPUT)
    assert len(scheduler.running) == 1
    assert len(scheduler.waiting) == 1

    # Only 1 can be scheduled - 4th (and last token).
    output = scheduler.schedule()
    _assert_right_scheduler_output(
        output,
        # no connector_metadata
        num_requests=0,
        expected_num_scheduled_tokens=1,
    )
    assert len(scheduler.waiting) == 1
    assert len(scheduler.running) == 1
    _ = scheduler.update_from_output(output, MODEL_RUNNER_OUTPUT)
    assert len(scheduler.running) == 0
    # All memory should be freed since nothing is running.
    assert scheduler.kv_cache_manager.get_num_free_blocks() == NUM_BLOCKS - 1

    # Restarts the preempted request - generate 3rd token.
    # This will have a local and remote cache hit.
    output = scheduler.schedule()
    if is_async:
        waiting_req_ids = [
            req.request_id
            for req in scheduler.kv_holding_waiting
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        ]
        assert len(waiting_req_ids) == 1
        _step_until_kv_transfer_finished(scheduler, waiting_req_ids)
        output = scheduler.schedule()

    _assert_right_scheduler_output(
        output,
        # 1 remote kv_cache hit!
        num_requests=1,
        # Only 1 block was preempted and there is a single
        # remote hit. So only single new token is scheduled.
        expected_num_scheduled_tokens=1,
    )
    assert len(scheduler.running) == 1
    assert len(scheduler.waiting) == 0
    # A resumed (previously preempted) request is emitted as a
    # NewRequestData rather than a cached request.
    assert output.scheduled_cached_reqs.num_reqs == 0
    assert len(output.scheduled_new_reqs) == 1
    _ = scheduler.update_from_output(output, MODEL_RUNNER_OUTPUT)
    assert len(scheduler.running) == 1
    assert len(scheduler.waiting) == 0

    # Only 1 can be scheduled - 4th (and last token).
    output = scheduler.schedule()
    _assert_right_scheduler_output(
        output,
        # no connector_metadata
        num_requests=0,
        expected_num_scheduled_tokens=1,
    )
    assert output.scheduled_cached_reqs.num_reqs == 1
    assert output.scheduled_new_reqs == []
    assert len(scheduler.running) == 1
    _ = scheduler.update_from_output(output, MODEL_RUNNER_OUTPUT)
    assert len(scheduler.running) == 0
    # All memory should be freed since nothing is running.
    assert scheduler.kv_cache_manager.get_num_free_blocks() == NUM_BLOCKS - 1


def make_output(scheduler: Scheduler):
    return ModelRunnerOutput(
        req_ids=[req.request_id for req in scheduler.running],
        sampled_token_ids=[[1000]] * len(scheduler.running),
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def assert_scheduler_empty(scheduler: Scheduler):
    """Confirm the scheduler is "empty" - i.e. no leaks."""
    # Scheduler Metadata.
    assert len(scheduler.requests) == 0
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 0
    assert len(scheduler.finished_req_ids) == 0

    # EncoderCacheManager.
    assert len(scheduler.encoder_cache_manager.freed) == 0
    assert len(scheduler.encoder_cache_manager.cached) == 0

    assert_kv_cache_empty(scheduler.kv_cache_manager)


def test_memory_leak():
    """Test that we do not have a memory leak."""
    scheduler = create_scheduler(enable_prefix_caching=True)

    NUM_REQUESTS = 5
    NUM_TOKENS = 10
    MAX_TOKENS = 10
    requests = create_requests(
        num_requests=NUM_REQUESTS, num_tokens=NUM_TOKENS, max_tokens=MAX_TOKENS
    )

    # Add each request.
    for request in requests:
        scheduler.add_request(request)
        scheduler_output = scheduler.schedule()
        model_runner_output = make_output(scheduler)
        scheduler.update_from_output(scheduler_output, model_runner_output)

    # Iterate until done.
    while True:
        scheduler_output = scheduler.schedule()
        if len(scheduler.running) == 0:
            break
        model_runner_output = make_output(scheduler)
        scheduler.update_from_output(scheduler_output, model_runner_output)

    # Confirm no memory leak.
    assert_scheduler_empty(scheduler)


def create_scheduler_with_priority(
    model: str = "facebook/opt-125m",
    max_num_seqs: int = 16,
    max_num_batched_tokens: int = 8192,
    enable_prefix_caching: bool = False,
    long_prefill_token_threshold: int = 0,
    disable_chunked_mm_input: bool = False,
    use_kv_connector: bool = False,
    num_blocks: int = 10000,
    block_size: int = 16,
    max_model_len: int | None = None,
    num_speculative_tokens: int | None = None,
    use_ec_connector: bool = False,
    ec_role: str | None = None,
) -> Scheduler:
    """Create scheduler with priority policy enabled.

    Args:
      model: model under test
      max_num_seqs: max sequences to schedule
      max_num_batch_tokens: max num tokens to batch
      enable_prefix_caching: optionally force APC config
                             (True/False) or use default
                             (False)

    Returns:
      {class}`Scheduler` instance with priority scheduling

    """
    model_config = ModelConfig(model=model, dtype="float16", seed=42)
    if max_model_len is None:
        max_model_len = max_num_batched_tokens
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len,
        long_prefill_token_threshold=long_prefill_token_threshold,
        disable_chunked_mm_input=disable_chunked_mm_input,
        enable_chunked_prefill=True,
        is_encoder_decoder=model_config.is_encoder_decoder,
        policy="priority",  # Enable priority scheduling
        # Ensure admission/preemption mechanics are deterministic
        watermark=0.0,
    )
    # Cache config, optionally force APC
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=enable_prefix_caching,
    )
    kv_transfer_config = (
        KVTransferConfig(
            kv_connector="ExampleConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"shared_storage_path": "local_storage"},
        )
        if use_kv_connector
        else None
    )

    speculative_config: SpeculativeConfig | None = None
    if num_speculative_tokens is not None:
        speculative_config = SpeculativeConfig(
            model="ngram", num_speculative_tokens=num_speculative_tokens
        )

    ec_transfer_config = (
        ECTransferConfig(
            ec_connector="ECExampleConnector",
            ec_role=ec_role,
            ec_connector_extra_config={"shared_storage_path": "/tmp/ec_test"},
        )
        if use_ec_connector
        else None
    )

    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        kv_transfer_config=kv_transfer_config,
        speculative_config=speculative_config,
        ec_transfer_config=ec_transfer_config,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,  # A large number of blocks to hold all requests
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )
    cache_config.num_gpu_blocks = num_blocks
    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        collect_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=block_size,
        hash_block_size=block_size,
    )
    return scheduler


_none_hash_initialized = False


def create_requests_with_priority(
    num_requests: int,
    priorities: list[int],
    arrival_times: list[float] | None = None,
    num_tokens: int = 10,
    mm_hashes_list: list[list[str]] | None = None,
    mm_positions: list[list[PlaceholderRange]] | None = None,
    max_tokens: int = 16,
    stop_token_ids: list[int] | None = None,
    prompt_logprobs: int | None = None,
    starting_idx: int = 0,
    same_prompt: bool = False,
    block_size: int = 16,
    req_ids: list[str] | None = None,
):
    """Create requests with specified priorities and arrival times."""
    assert len(priorities) == num_requests
    if arrival_times is not None:
        assert len(arrival_times) == num_requests
    else:
        arrival_times = [float(i) for i in range(num_requests)]

    global _none_hash_initialized
    if not _none_hash_initialized:
        init_none_hash(sha256)
        _none_hash_initialized = True

    block_hasher = get_request_block_hasher(block_size, sha256)
    sampling_params = SamplingParams(
        ignore_eos=False,
        max_tokens=max_tokens,
        stop_token_ids=stop_token_ids,
        prompt_logprobs=prompt_logprobs,
    )
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    requests = []

    if mm_hashes_list is not None:
        # NOTE: allow manual input; some mm items can have the same identifier
        # no. of mm_hashes and mm_positions for each request should be identical
        assert mm_positions is not None, (
            "mm_positions must be provided when mm_hashes_list is provided"
        )
        assert len(mm_hashes_list) == len(mm_positions) == num_requests
        assert [len(h) for h in mm_hashes_list] == [len(p) for p in mm_positions]

        # Since same identifier would imply they are identical encoder output
        # Verify mm items with identical identifier are having mm_position.length
        seen_hashes: dict[str, int] = {}

    if req_ids:
        assert len(req_ids) == num_requests
    else:
        req_ids = [f"{i + starting_idx}" for i in range(num_requests)]

    for i in range(num_requests):
        mm_features = []

        for j, position in enumerate(
            mm_positions[i] if mm_positions is not None else []
        ):
            if mm_hashes_list is not None:
                identifier = mm_hashes_list[i][j]

                # Verify if position length is identical
                position_length = position.length
                if identifier in seen_hashes:
                    assert seen_hashes[identifier] == position_length, (
                        f"mm_hash '{identifier}' has inconsistent position lengths: "
                        f"previously {seen_hashes[identifier]}, now {position_length} "
                        f"at request {i}, position {j}"
                    )
                else:
                    seen_hashes[identifier] = position_length
            else:
                # Unique dummy hash for each mm item
                identifier = f"hash{i}_{j}"
            mm_feature = MultiModalFeatureSpec(
                data=MultiModalKwargsItem.dummy(),
                mm_position=position,
                identifier=identifier,
                modality="image",
            )
            mm_features.append(mm_feature)

        prompt_token_ids = (
            [starting_idx] * num_tokens
            if same_prompt
            else [i + starting_idx] * num_tokens
        )
        request = Request(
            request_id=req_ids[i],
            prompt_token_ids=prompt_token_ids,
            sampling_params=sampling_params,
            pooling_params=None,
            mm_features=mm_features if mm_features else None,
            arrival_time=arrival_times[i],
            priority=priorities[i],
            block_hasher=block_hasher,
        )
        requests.append(request)
    return requests


def test_priority_scheduling_basic_ordering():
    """Test that requests are scheduled in priority order
    (lower value = higher priority)."""
    scheduler = create_scheduler_with_priority()

    # Create requests with different priorities
    # Priority 0 (highest), 1, 2 (lowest)
    priorities = [2, 0, 1]  # Add in non-priority order
    arrival_times = [1.0, 2.0, 3.0]  # All different arrival times
    requests = create_requests_with_priority(
        num_requests=3, priorities=priorities, arrival_times=arrival_times
    )

    # Add requests in non-priority order
    for request in requests:
        scheduler.add_request(request)

    # Schedule and verify priority order
    output = scheduler.schedule()

    # Should schedule all requests since they fit in budget
    assert len(output.scheduled_new_reqs) == 3

    # Verify they are scheduled in priority order:
    # req_1 (priority 0), req_2 (priority 1), req_0 (priority 2)
    scheduled_req_ids = [req.req_id for req in output.scheduled_new_reqs]
    assert scheduled_req_ids == ["1", "2", "0"]


def test_priority_scheduling_arrival_time_tiebreaker():
    """Test that arrival time is used
    as tiebreaker when priorities are equal."""
    scheduler = create_scheduler_with_priority()

    # Create requests with same priority but different arrival times
    priorities = [1, 1, 1]  # All same priority
    arrival_times = [3.0, 1.0, 2.0]  # Different arrival times
    requests = create_requests_with_priority(
        num_requests=3, priorities=priorities, arrival_times=arrival_times
    )

    # Add requests in non-arrival order
    for request in requests:
        scheduler.add_request(request)

    # Schedule and verify arrival time order
    output = scheduler.schedule()

    # Should schedule all requests since they fit in budget
    assert len(output.scheduled_new_reqs) == 3

    # Verify they are scheduled in arrival time order:
    # req_1 (1.0), req_2 (2.0), req_0 (3.0)
    scheduled_req_ids = [req.req_id for req in output.scheduled_new_reqs]
    assert scheduled_req_ids == ["1", "2", "0"]


def test_priority_scheduling_mixed_priority_and_arrival():
    """Test priority scheduling with mixed priorities and arrival times."""
    scheduler = create_scheduler_with_priority()

    # Create requests with mixed priorities and arrival times
    priorities = [2, 1, 1, 0]  # Mixed priorities
    arrival_times = [1.0, 3.0, 2.0, 4.0]  # Mixed arrival times
    requests = create_requests_with_priority(
        num_requests=4, priorities=priorities, arrival_times=arrival_times
    )

    # Add requests
    for request in requests:
        scheduler.add_request(request)

    # Schedule and verify order
    output = scheduler.schedule()

    # Should schedule all requests since they fit in budget
    assert len(output.scheduled_new_reqs) == 4

    # Expected order:
    # 1. req_3 (priority 0, arrival 4.0)
    # 2. req_2 (priority 1, arrival 2.0) - earlier arrival than req_1
    # 3. req_1 (priority 1, arrival 3.0)
    # 4. req_0 (priority 2, arrival 1.0)
    scheduled_req_ids = [req.req_id for req in output.scheduled_new_reqs]
    assert scheduled_req_ids == ["3", "2", "1", "0"]


def test_priority_scheduling_preemption():
    """Test that under KV block pressure the scheduler preempts the
    lowest-priority *running* request, not the highest-priority one.

    A low-priority request starts running first. Then a high-priority
    request arrives and is admitted to running.  When block pressure
    builds, the scheduler preempts the low-priority running request
    while keeping the high-priority one.

    Block math
    ----------
    block_size = 16, num_blocks = 6 (1 null → 5 usable).

    Phase 1: lo1 (priority 5, 32 tokens) → 2 blocks.  3 free.
             Decode → lo1 has 33 tokens (needs 3rd block on next schedule).
    Phase 2: hi1 (priority 0, 32 tokens) arrives.
             schedule() allocates lo1's 3rd block (3 used) and admits
             hi1 (2 blocks) → 5 used, 0 free. Both running.
             Decode → lo1 34 tokens, hi1 33 tokens.
    Phase 3: schedule() → hi1 needs 3rd block, 0 free → preemption.
             lo1 (priority 5) is preempted, hi1 (priority 0) survives.
    """
    block_size = 16
    num_blocks = 6  # 1 null block → 5 usable
    num_tokens = block_size * 2  # 32 tokens = exactly 2 blocks

    scheduler = create_scheduler_with_priority(
        max_num_seqs=3,
        max_num_batched_tokens=200,
        num_blocks=num_blocks,
        block_size=block_size,
    )

    # --- Phase 1: low-priority request starts running ---
    lo1 = create_requests_with_priority(
        num_requests=1,
        priorities=[5],
        arrival_times=[1.0],
        num_tokens=num_tokens,
        req_ids=["lo1"],
    )[0]
    scheduler.add_request(lo1)

    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 1

    # Decode: lo1 now has 33 tokens (crosses 32-token boundary).
    model_output = ModelRunnerOutput(
        req_ids=["lo1"],
        sampled_token_ids=[[100]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_output)

    # --- Phase 2: high-priority request arrives AFTER lo1 is running ---
    hi1 = create_requests_with_priority(
        num_requests=1,
        priorities=[0],
        arrival_times=[2.0],
        num_tokens=num_tokens,
        req_ids=["hi1"],
    )[0]
    scheduler.add_request(hi1)

    # schedule(): lo1 gets its 3rd block (3 used), hi1 admitted (5 used,
    # 0 free).  Both are now running.
    output = scheduler.schedule()
    assert any(r.req_id == "hi1" for r in output.scheduled_new_reqs)
    assert len(scheduler.running) == 2

    # Decode: lo1 → 34 tokens, hi1 → 33 tokens.
    model_output = ModelRunnerOutput(
        req_ids=["lo1", "hi1"],
        sampled_token_ids=[[101], [100]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_output)

    # --- Phase 3: preemption with mixed-priority running requests ---
    # hi1 needs a 3rd block but 0 are free.  The scheduler picks the
    # lowest-priority running request to preempt:
    #   max(running, key=(priority, arrival_time)) → lo1 (5 > 0).
    output = scheduler.schedule()

    lo1_req = scheduler.requests["lo1"]
    assert lo1_req.status == RequestStatus.PREEMPTED, (
        "Expected low-priority 'lo1' to be preempted"
    )
    assert any(req.request_id == "hi1" for req in scheduler.running), (
        "High-priority 'hi1' should still be running"
    )


def test_priority_scheduling_no_preemption_when_space_available():
    """Test that preemption doesn't happen
    when there's space for new requests."""
    scheduler = create_scheduler_with_priority(
        max_num_seqs=3,  # Allow 3 concurrent requests
        max_num_batched_tokens=200,  # Sufficient token budget
    )

    # Add two low-priority running requests
    low_priority_requests = create_requests_with_priority(
        num_requests=2,
        priorities=[5, 5],
        arrival_times=[1.0, 2.0],
        num_tokens=30,
        req_ids=["lo1", "lo2"],
    )

    for request in low_priority_requests:
        scheduler.add_request(request)

    output = scheduler.schedule()
    model_output = ModelRunnerOutput(
        req_ids=[req.request_id for req in low_priority_requests],
        sampled_token_ids=[[100] for _ in low_priority_requests],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_output)

    # Add high-priority request
    high_priority_request = create_requests_with_priority(
        num_requests=1,
        priorities=[0],
        arrival_times=[3.0],
        num_tokens=30,
        req_ids=["hi1"],
    )[0]

    scheduler.add_request(high_priority_request)

    # Schedule - should not preempt since there's space
    output = scheduler.schedule()

    # Should schedule the new request without preemption
    assert len(output.scheduled_new_reqs) == 1
    assert len(scheduler.running) == 3  # All three requests running
    assert len(scheduler.waiting) == 0  # No requests waiting


def test_priority_scheduling_preemption_victim_selection():
    """Test that the correct victim is selected for
    preemption based on priority and arrival time."""
    # This test verifies the priority-based victim selection logic
    # by checking the waiting queue order after adding requests with different
    # priorities
    scheduler = create_scheduler_with_priority(
        max_num_seqs=1,  # Force sequential processing to test priority order
    )

    # Create requests with different priorities
    requests = create_requests_with_priority(
        num_requests=3,
        priorities=[3, 2, 0],  # Different priorities: low, medium, high
        arrival_times=[1.0, 2.0, 3.0],
        num_tokens=10,
    )

    # Add all requests
    for request in requests:
        scheduler.add_request(request)

    # Schedule - should only schedule the highest priority request
    # (req_2, priority 0)
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 1
    assert output.scheduled_new_reqs[0].req_id == "2"  # Highest priority

    # Verify the waiting queue has the remaining requests in priority order
    assert len(scheduler.waiting) == 2

    # Extract waiting requests and verify priority order
    waiting_requests = list(scheduler.waiting)

    waiting_priorities = [req.priority for req in waiting_requests]
    waiting_req_ids = [req.request_id for req in waiting_requests]

    # Should be req_1 (priority 2) then req_0 (priority 3)
    assert waiting_priorities == [2, 3]
    assert waiting_req_ids == ["1", "0"]


def test_priority_scheduling_equal_priority_preemption():
    """Test arrival time tiebreaker when requests have equal priority."""
    # This test verifies that arrival time is used as a tiebreaker for equal
    # priorities
    scheduler = create_scheduler_with_priority(
        max_num_seqs=1,  # Force sequential processing
    )

    # Create requests with same priority but different arrival times
    requests = create_requests_with_priority(
        num_requests=3,
        priorities=[2, 2, 2],  # Same priority
        arrival_times=[3.0, 1.0, 2.0],  # Different arrival times
        num_tokens=10,
    )

    # Add all requests
    for request in requests:
        scheduler.add_request(request)

    # Schedule - should schedule the request with earliest arrival time
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 1
    assert output.scheduled_new_reqs[0].req_id == "1"  # Earliest arrival (1.0)

    # Verify the waiting queue has remaining requests in arrival time order
    assert len(scheduler.waiting) == 2

    # Extract waiting requests and verify arrival time order
    waiting_requests = list(scheduler.waiting)

    waiting_arrival_times = [req.arrival_time for req in waiting_requests]
    waiting_req_ids = [req.request_id for req in waiting_requests]

    # Should be req_2 (arrival 2.0) then req_0 (arrival 3.0)
    assert waiting_arrival_times == [2.0, 3.0]
    assert waiting_req_ids == ["2", "0"]


def test_priority_scheduling_waiting_queue_order():
    """Test that the waiting queue maintains priority order."""
    scheduler = create_scheduler_with_priority(
        max_num_seqs=1,  # Only one request can run at a time
    )

    # Create multiple requests with different priorities
    requests = create_requests_with_priority(
        num_requests=4,
        priorities=[3, 1, 2, 0],  # Mixed priorities
        arrival_times=[1.0, 2.0, 3.0, 4.0],
        num_tokens=10,
    )

    # Add all requests
    for request in requests:
        scheduler.add_request(request)

    # Schedule - should only schedule the highest priority request
    # (req_3, priority 0)
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 1
    assert output.scheduled_new_reqs[0].req_id == "3"

    # Verify waiting queue has remaining requests in priority order
    assert len(scheduler.waiting) == 3

    # Extract requests from waiting queue
    # (it's a heap, so we need to pop to see order)
    waiting_requests = list(scheduler.waiting)

    waiting_priorities = [req.priority for req in waiting_requests]
    waiting_req_ids = [req.request_id for req in waiting_requests]

    # Should be ordered by priority: req_1 (1), req_2 (2), req_0 (3)
    assert waiting_req_ids == ["1", "2", "0"]
    assert waiting_priorities == [1, 2, 3]


def test_priority_scheduling_fcfs_fallback():
    """Test that FCFS behavior is maintained when all
    requests have same priority."""
    scheduler = create_scheduler_with_priority()

    # Create requests with same priority but different arrival times
    priorities = [1, 1, 1, 1]  # All same priority
    arrival_times = [4.0, 1.0, 3.0, 2.0]  # Different arrival times
    requests = create_requests_with_priority(
        num_requests=4, priorities=priorities, arrival_times=arrival_times
    )

    # Add requests
    for request in requests:
        scheduler.add_request(request)

    # Schedule
    output = scheduler.schedule()

    # Should schedule all requests in arrival time order
    assert len(output.scheduled_new_reqs) == 4
    scheduled_req_ids = [req.req_id for req in output.scheduled_new_reqs]

    # Expected order by arrival time:
    # req_1 (1.0), req_3 (2.0), req_2 (3.0), req_0 (4.0)
    assert scheduled_req_ids == ["1", "3", "2", "0"]


def test_priority_scheduling_with_limited_slots():
    """Test priority scheduling when max_num_seqs limits concurrent requests."""
    scheduler = create_scheduler_with_priority(
        max_num_seqs=2,  # Only allow 2 concurrent requests
        max_num_batched_tokens=1000,  # Plenty of token budget
    )

    # Create requests with different priorities
    requests = create_requests_with_priority(
        num_requests=4,
        priorities=[3, 1, 2, 0],  # Mixed priorities
        arrival_times=[1.0, 2.0, 3.0, 4.0],
        num_tokens=10,
    )

    # Add all requests
    for request in requests:
        scheduler.add_request(request)

    # Schedule - should only schedule the 2 highest priority requests
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 2

    # Should schedule req_3 (priority 0) and req_1 (priority 1)
    scheduled_req_ids = [req.req_id for req in output.scheduled_new_reqs]
    assert "3" in scheduled_req_ids  # Priority 0
    assert "1" in scheduled_req_ids  # Priority 1

    # Remaining requests should be in waiting queue in priority order
    assert len(scheduler.waiting) == 2

    # Extract waiting requests and verify order
    waiting_requests = list(scheduler.waiting)
    waiting_priorities = [req.priority for req in waiting_requests]
    waiting_req_ids = [req.request_id for req in waiting_requests]

    # Should be req_2 (priority 2) then req_0 (priority 3)
    assert waiting_priorities == [2, 3]
    assert waiting_req_ids == ["2", "0"]


def test_priority_scheduling_heap_property():
    """Test that the waiting queue maintains heap
    property for priority scheduling."""
    scheduler = create_scheduler_with_priority(
        max_num_seqs=1,  # Only one request can run at a time
    )

    # Add requests in random priority order
    priorities = [5, 1, 8, 3, 2, 7, 4, 6]
    arrival_times = [float(i) for i in range(len(priorities))]
    requests = create_requests_with_priority(
        num_requests=len(priorities),
        priorities=priorities,
        arrival_times=arrival_times,
        num_tokens=10,
    )

    # Add all requests
    for request in requests:
        scheduler.add_request(request)

    # Schedule one request at a time and verify priority order
    scheduled_priorities = []

    while scheduler.waiting:
        output = scheduler.schedule()
        if output.scheduled_new_reqs:
            req = output.scheduled_new_reqs[0]
            scheduled_priorities.append(requests[int(req.req_id)].priority)

            # Simulate completion to make room for next request
            model_output = ModelRunnerOutput(
                req_ids=[req.req_id],
                sampled_token_ids=[[100]],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            )
            scheduler.update_from_output(output, model_output)

            # Finish the request to make room for the next one
            scheduler.finish_requests(req.req_id, RequestStatus.FINISHED_STOPPED)

    # Verify requests were scheduled in priority order (lowest value first)
    expected_priorities = sorted(priorities)
    assert scheduled_priorities == expected_priorities


def test_schedule_skip_tokenizer_init():
    scheduler = create_scheduler(skip_tokenizer_init=True)
    requests = create_requests(num_requests=5)
    for request in requests:
        scheduler.add_request(request)
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == len(requests)


def test_schedule_skip_tokenizer_init_structured_output_request():
    scheduler = create_scheduler(skip_tokenizer_init=True)
    structured_outputs_params = StructuredOutputsParams(regex="[0-9]+")
    sampling_params = SamplingParams(
        ignore_eos=False,
        max_tokens=16,
        structured_outputs=structured_outputs_params,
    )
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    request = Request(
        request_id="0",
        prompt_token_ids=[0, 1],
        mm_features=None,
        sampling_params=sampling_params,
        pooling_params=None,
    )
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 0
    assert len(scheduler.running) == 0
    assert len(scheduler.waiting) == 1
    assert len(scheduler.deferred_waiting) == 1


@pytest.mark.parametrize("async_grammar", [True, False])
def test_grammar_compile_error_finishes_only_request(async_grammar: bool):
    scheduler = create_scheduler()
    manager = scheduler.structured_output_manager
    manager.backends["xgrammar"] = Mock()
    manager.backends["xgrammar"].compile_grammar.side_effect = RuntimeError(  # type: ignore[attr-defined]
        "forced FSM compilation error"
    )
    manager._use_async_grammar_compilation = async_grammar

    structured_outputs = StructuredOutputsParams(json='{"type": "object"}')
    structured_outputs._backend = "xgrammar"
    sampling_params = SamplingParams(
        max_tokens=16, structured_outputs=structured_outputs
    )
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    request = Request(
        request_id="grammar-error",
        prompt_token_ids=[0, 1],
        sampling_params=sampling_params,
        pooling_params=None,
    )

    manager.grammar_init(request)
    assert request.structured_output_request is not None
    grammar_future = request.structured_output_request._grammar
    assert isinstance(grammar_future, Future)
    assert isinstance(grammar_future.exception(timeout=5), RuntimeError)

    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()
    assert not scheduler_output.num_scheduled_tokens

    engine_core_outputs = scheduler.update_from_output(
        scheduler_output,
        ModelRunnerOutput(req_ids=[]),
    )

    assert request.status == RequestStatus.FINISHED_ERROR
    assert request.request_id not in scheduler.requests
    output = engine_core_outputs[0].outputs[0]
    assert output.request_id == request.request_id
    assert output.finish_reason == FinishReason.ERROR
    assert output.stop_reason is None
    assert output.error == RequestError(
        code="validation_error",
        message="Invalid structured outputs: forced FSM compilation error",
    )

    healthy_request = create_requests(num_requests=1, req_ids=["healthy-request"])[0]
    scheduler.add_request(healthy_request)
    next_output = scheduler.schedule()
    assert [req.req_id for req in next_output.scheduled_new_reqs] == [
        healthy_request.request_id
    ]


def test_abort_request_when_structured_output_fsm_cannot_advance():
    scheduler = object.__new__(Scheduler)
    sampling_params = SamplingParams(ignore_eos=True, max_tokens=4)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)

    request = Request(
        request_id="0",
        prompt_token_ids=[0, 1],
        mm_features=None,
        sampling_params=sampling_params,
        pooling_params=None,
    )
    request.structured_output_request = Mock()
    request.structured_output_request.grammar = Mock(spec=StructuredOutputGrammar)
    request.status = RequestStatus.RUNNING
    request.num_computed_tokens = request.num_tokens

    scheduler.perf_metrics = None
    scheduler.spec_decode_metrics_level = "none"
    scheduler.prefill_hold = None
    scheduler.connector = None
    scheduler.ec_connector = None
    scheduler.structured_output_manager = Mock()
    scheduler.structured_output_manager.accept_tokens.return_value = False
    scheduler.requests = {request.request_id: request}
    scheduler.running = [request]
    scheduler.waiting = Mock()
    scheduler.kv_cache_manager = Mock()
    scheduler.kv_cache_manager.take_events.return_value = None
    scheduler.kv_cache_manager.estimate_cached_tokens.return_value = 0
    scheduler.kv_event_publisher = Mock()
    scheduler.finished_req_ids = set()
    scheduler.finished_req_ids_dict = None
    scheduler.aux_output_connector = None
    scheduler.grammar_compile_error_reqs = {}
    scheduler.encoder_cache_mismatch_reqs = set()
    scheduler.dropped_streaming_updates = []
    scheduler.vllm_config = Mock()
    scheduler.return_sampling_mask = False
    scheduler.recompute_kv_load_failures = False
    scheduler.defer_block_free = False
    scheduler.num_spec_tokens = 0
    scheduler.has_mamba_layers = False
    scheduler.make_stats = Mock(return_value=None)  # type: ignore[method-assign]
    scheduler.max_model_len = 128

    def free_request(req: Request, delay_free_blocks: bool = False):
        scheduler.finished_req_ids.add(req.request_id)
        scheduler.requests.pop(req.request_id, None)
        return None, None

    scheduler._free_request = Mock(  # type: ignore[method-assign]
        side_effect=free_request
    )

    output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={request.request_id: 1},
        total_num_scheduled_tokens=1,
        scheduled_encoder_inputs={},
        scheduled_spec_decode_tokens={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )

    model_runner_output = ModelRunnerOutput(
        req_ids=[request.request_id],
        sampled_token_ids=[[123]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    engine_core_outputs = scheduler.update_from_output(output, model_runner_output)

    scheduler.structured_output_manager.accept_tokens.assert_called_once_with(
        request, [123]
    )
    assert request.resumable is False
    assert request.status == RequestStatus.FINISHED_ERROR
    assert request.request_id not in scheduler.requests
    assert not scheduler.running
    scheduler._free_request.assert_called_once_with(request)
    assert len(engine_core_outputs[0].outputs) == 1
    engine_core_output = engine_core_outputs[0].outputs[0]
    assert engine_core_output.request_id == request.request_id
    assert engine_core_output.new_token_ids == [123]
    assert engine_core_output.finish_reason == FinishReason.ERROR


@pytest.mark.parametrize(
    "use_ec_connector, ec_role", [(False, None), (True, "ec_consumer")]
)
def test_priority_scheduling_preemption_and_resumption_when_out_of_kv(
    use_ec_connector, ec_role
):
    """Test that priority scheduling preempts lower priority requests
    when out of KV cache space."""
    # Create scheduler with very limited memory to force preemption
    scheduler = create_scheduler_with_priority(
        max_num_seqs=2,  # Allow multiple requests
        max_num_batched_tokens=200,
        num_blocks=5,  # Can hold 64 tokens (first block is null)
        block_size=16,  # Standard block size
        use_kv_connector=True,
        # encoder connector should not affect test results
        use_ec_connector=use_ec_connector,
        ec_role=ec_role,
    )

    # Create a request and schedule it
    request_low = create_requests_with_priority(
        num_requests=1,
        priorities=[1],
        arrival_times=[0.0],
        num_tokens=30,
        starting_idx=0,
    )[0]
    scheduler.add_request(request_low)
    # 1st schedule
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 1
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 1

    # Simulate model execution - 1st decode
    model_output = ModelRunnerOutput(
        req_ids=[request_low.request_id],
        sampled_token_ids=[[100]],
        # spec_token_ids=None,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_output)

    # Create a high priority request and schedule it
    request_high = create_requests_with_priority(
        num_requests=1,
        priorities=[0],
        arrival_times=[1.0],
        num_tokens=32,
        starting_idx=1,
    )[0]
    scheduler.add_request(request_high)
    # 2nd schedule
    output = scheduler.schedule()
    # KV cache should be full at this point
    assert scheduler.kv_cache_manager.get_num_free_blocks() == 0
    assert len(output.scheduled_new_reqs) == 1
    assert output.scheduled_cached_reqs.num_reqs == 1
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 2

    # Simulate model execution - 2nd decode
    requests = [request_low, request_high]
    model_output = ModelRunnerOutput(
        req_ids=[req.request_id for req in requests],
        sampled_token_ids=[[100] for _ in requests],
        # spec_token_ids=None,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_output)

    # 3rd schedule - this should trigger preemption
    # req_low needs 32 tokens = 2 blocks
    # req_high needs 33 tokens = 3 blocks
    # so doesn't fit in 4 blocks.
    output = scheduler.schedule()

    # Should have preempted req_low
    assert len(output.scheduled_new_reqs) == 0
    assert output.scheduled_cached_reqs.num_reqs == 1
    assert output.scheduled_cached_reqs.req_ids[0] == request_high.request_id
    assert scheduler.requests[request_low.request_id].status == RequestStatus.PREEMPTED
    assert len(scheduler.waiting) == 1
    assert len(scheduler.running) == 1

    # Simulate model execution - 3rd decode
    model_output = ModelRunnerOutput(
        req_ids=[req.request_id for req in requests],
        sampled_token_ids=[[], [100]],
        # spec_token_ids=None,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    # Finish the requests to make room for the preempted requests to resume
    scheduler.update_from_output(output, model_output)
    scheduler.finish_requests(request_high.request_id, RequestStatus.FINISHED_STOPPED)

    # 4th Schedule - this should trigger the resumption
    output = scheduler.schedule()
    scheduled_cached_reqs = output.scheduled_cached_reqs

    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 1

    # The resumed request is emitted as a NewRequestData, carrying its full
    # token ids in prefill_token_ids.
    assert scheduled_cached_reqs.num_reqs == 0
    assert len(output.scheduled_new_reqs) == 1
    new_req = output.scheduled_new_reqs[0]
    assert new_req.req_id == request_low.request_id
    # Resumed tokens include 30 prompt tokens and 2 decoded tokens.
    assert new_req.prefill_token_ids is not None
    assert len(new_req.prefill_token_ids) == 32
    assert new_req.prefill_token_ids[31] == 100


@pytest.mark.parametrize(
    ("enable_chunked_prefill", "is_encoder_decoder", "expect_enabled"),
    [
        (True, False, True),
        (False, False, False),
        # Encoder-decoder models should always have it disabled
        (False, True, False),
        (True, True, False),
    ],
)
def test_chunked_prefill_disabled_for_encoder_decoder(
    enable_chunked_prefill: bool, is_encoder_decoder: bool, expect_enabled: bool
) -> None:
    """Validate that chunked prefill is appropriately disabled for
    encoder-decoder models."""
    scheduler_config = SchedulerConfig(
        enable_chunked_prefill=enable_chunked_prefill,
        is_encoder_decoder=is_encoder_decoder,
        # Must <= max_num_batched_tokens if chunked prefill is disabled
        max_model_len=SchedulerConfig.DEFAULT_MAX_NUM_BATCHED_TOKENS,
    )

    # `is_encoder_decoder` should only be used during construction
    # of the config, and otherwise stored in the model config.
    assert "is_encoder_decoder" not in vars(scheduler_config)
    assert "is_encoder_decoder" not in [
        f.name for f in dataclasses.fields(scheduler_config)
    ]
    _validate_chunked_prefill_settings_for_encoder_decoder(
        scheduler_config, is_encoder_decoder, expect_enabled
    )

    # Ensure it is retained in VllmConfig, even after its post-init.
    vllm_config = VllmConfig(scheduler_config=scheduler_config)
    _validate_chunked_prefill_settings_for_encoder_decoder(
        vllm_config.scheduler_config, is_encoder_decoder, expect_enabled
    )


def _validate_chunked_prefill_settings_for_encoder_decoder(
    scheduler_config: SchedulerConfig, is_encoder_decoder: bool, expect_enabled: bool
) -> None:
    """Validate chunked prefill settings in the scheduler config for
    encoder-decoder models."""
    assert scheduler_config.enable_chunked_prefill is expect_enabled
    if is_encoder_decoder:
        # Encoder-decoder models should automatically disable chunked multimodal
        # inputs as well
        assert scheduler_config.disable_chunked_mm_input is not expect_enabled
    if is_encoder_decoder and not expect_enabled:
        assert scheduler_config.long_prefill_token_threshold == 0


# ==============================================================================
# EPD (Encoder-Prefill-Decode) Encoder-cache-specific tests start
# NOTE: In E->P->D disagg case, both KV and EC Connector works in P instance
# Unless specify, the existence of KV Connector should not affect any test results
# ==============================================================================


def _assert_right_encoder_cache_allocated(
    scheduler: Scheduler,
    hashes_to_check: list[str] | None = None,
    requests: list[Request] | None = None,
    expected_total_allocated: int | None = None,
):
    """Check whether encoder cache is allocated correctly."""
    encoder_cache_manager = scheduler.encoder_cache_manager

    # Verify encoder cache manager exists
    assert encoder_cache_manager is not None, "Encoder cache manager should exist"

    # Verify number of cache
    if expected_total_allocated is not None:
        assert len(encoder_cache_manager.cached) == expected_total_allocated
        if expected_total_allocated == 0:
            return

    # Verify each request with MM data is in cache
    cached_hashes = set(encoder_cache_manager.cached.keys())

    if hashes_to_check:
        missed_hashes = set(hashes_to_check) - cached_hashes
        assert not missed_hashes, (
            f"Miss hashes: {missed_hashes} "
            f"Existing encoder cache: {encoder_cache_manager.cached}"
        )

    for req in requests if requests is not None else []:
        if req.mm_features:
            mm_hashes = [f.identifier for f in req.mm_features]
            req_hashes = set(mm_hashes)  # unique hashes set
            missed_hashes = req_hashes - cached_hashes
            assert not missed_hashes, (
                f"Miss hashes in cache for request {req.request_id}: {missed_hashes} "
                f"Existing encoder cache: {encoder_cache_manager.cached}"
            )


def _assert_right_ec_connector_metadata(
    output: SchedulerOutput,
    mm_features_list: list[MultiModalFeatureSpec],
):
    """Verify that ECConnector metadata EXACTLY matches the input MM data."""
    # Get the connector metadata
    metadata = output.ec_connector_metadata
    assert isinstance(metadata, ECExampleConnectorMetadata)

    # Create lookup dictionaries for efficient access
    metadata_dict = {mm_data.mm_hash: mm_data for mm_data in metadata.mm_datas}

    # Check all required identifiers exist in metadata; and no extra
    # In ECExampleConnector format
    # NOTE: even having same identifier, the mm_features can be different
    # since their mm_position can be in different offsets, etc
    identifiers_dict = {f.identifier for f in mm_features_list}
    assert set(metadata_dict.keys()) == identifiers_dict

    # Verify the info matches
    for mm_feature in mm_features_list:
        identifier = mm_feature.identifier
        assert metadata_dict[identifier].mm_hash == identifier
        assert metadata_dict[identifier].num_token == mm_feature.mm_position.length


def _assert_right_encoder_inputs(
    output: SchedulerOutput,
    check_exist: bool | None = True,
    requests: list[Request] | None = None,
    expected_encoder_inputs: list[list[int]] | None = None,
    expected_total_reqs: int | None = None,
):
    """Verify that requests/mm_hashes should (not) in scheduled encoder input
    If check_exist is False, this function returns True
    if requests are NOT in encoder inputs"""
    # Get the scheduled encoder inputs
    # NOTE: scheduled_encoder_inputs is a dictionary with request id as key
    scheduled_encoder_inputs = output.scheduled_encoder_inputs

    # Check if scheduled_encoder_inputs is empty as expected
    if expected_total_reqs is not None:
        assert len(scheduled_encoder_inputs) == expected_total_reqs
        if expected_total_reqs == 0:
            return

    # Number of expected encoder inputs should match number of requests
    if expected_encoder_inputs:
        assert check_exist and requests is not None  # only support expect input exist
        assert len(requests) == len(expected_encoder_inputs)

    # Check request (not) exist as expected
    for i, request in enumerate(requests if requests is not None else []):
        assert (request.request_id in scheduled_encoder_inputs) is check_exist, (
            f"Request {request.request_id} presence mismatch: expected {check_exist}, "
            f"got {request.request_id in scheduled_encoder_inputs}"
        )
        if expected_encoder_inputs:
            scheduled_encoder_input = scheduled_encoder_inputs[request.request_id]
            assert scheduled_encoder_input == expected_encoder_inputs[i]


def test_scheduler_no_ec_connector_by_default():
    """Test scheduler doesn't have EC connector by default."""
    scheduler = create_scheduler()
    assert scheduler.ec_connector is None


def test_mamba_align_encoder_cache_cap_makes_progress():
    """Two individually cacheable images must not deadlock Mamba alignment."""
    block_size = 768
    encoder_cache_size = 600
    scheduler = create_scheduler(
        max_num_batched_tokens=8192,
        block_size=block_size,
        enable_prefix_caching=True,
    )
    scheduler.need_mamba_block_aligned_split = True
    scheduler.max_num_encoder_input_tokens = encoder_cache_size
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=encoder_cache_size)

    first_image_end = 510
    request = create_requests(
        num_requests=1,
        num_tokens=1010,
        mm_positions=[
            [
                PlaceholderRange(offset=0, length=500),
                PlaceholderRange(offset=first_image_end, length=500),
            ]
        ],
        max_tokens=1,
        block_size=block_size,
        req_ids=["req"],
    )[0]
    scheduler.add_request(request)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens[request.request_id] == first_image_end
    assert output.scheduled_encoder_inputs[request.request_id] == [0]

    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )

    output = scheduler.schedule()
    next_block_boundary = block_size
    assert output.num_scheduled_tokens[request.request_id] == (
        next_block_boundary - first_image_end
    )
    assert output.scheduled_encoder_inputs[request.request_id] == [1]


def test_mamba_align_eagle_schedules_encoder_at_boundary():
    """EAGLE lookahead at an aligned MM boundary requires encoder cache."""
    block_size = 512
    scheduler = create_scheduler(
        max_num_batched_tokens=700,
        max_model_len=2048,
        block_size=block_size,
        enable_prefix_caching=True,
    )
    scheduler.need_mamba_block_aligned_split = True
    scheduler.num_hash_lookahead_tokens = 1
    scheduler.num_prefill_lookahead = 1
    scheduler.max_num_encoder_input_tokens = 2048
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=2048)

    request = create_requests(
        num_requests=1,
        num_tokens=1200,
        mm_positions=[[PlaceholderRange(offset=block_size, length=100)]],
        max_tokens=1,
        block_size=block_size,
        req_ids=["req"],
    )[0]
    scheduler.add_request(request)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens[request.request_id] == block_size
    assert output.scheduled_encoder_inputs[request.request_id] == [0]


@pytest.mark.parametrize("use_kv_connector", [False, True])
def test_ec_connector_text_only_request(use_kv_connector):
    """Test text-only requests don't allocate encoder cache."""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        use_kv_connector=use_kv_connector,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )

    NUM_PROMPT_TOKENS = 100

    # Create text-only request (no mm_positions)
    requests = create_requests(
        num_requests=1,
        num_tokens=NUM_PROMPT_TOKENS,
    )
    assert not requests[0].mm_features  # No MM data

    scheduler.add_request(requests[0])
    output = scheduler.schedule()

    # Should schedule
    assert len(output.scheduled_new_reqs) == 1

    # Scheduled tokens should equal prompt tokens exactly
    scheduled = output.num_scheduled_tokens[requests[0].request_id]
    assert scheduled == NUM_PROMPT_TOKENS, (
        f"Text-only should schedule {NUM_PROMPT_TOKENS}, got {scheduled}"
    )

    # Encoder cache should be empty
    _assert_right_encoder_cache_allocated(scheduler, expected_total_allocated=0)

    # ECConnector should carry no metadata
    _assert_right_ec_connector_metadata(output, mm_features_list=[])

    # Scheduled encoder input should be empty; no mm to compute
    _assert_right_encoder_inputs(output, expected_total_reqs=0)


@pytest.mark.parametrize("use_kv_connector", [False, True])
def test_ec_connector_cache_hit_external_load(use_kv_connector):
    """Test ec_consumer loads from external cache when hit.
    A normal basic operation for EPD disaggrgation"""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        enable_prefix_caching=True,
        # kv connector should not effect test results
        use_kv_connector=use_kv_connector,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )
    assert scheduler.ec_connector is not None

    # Create MM request
    NUM_TOKENS = 200  # NOTE: includes mm tokens
    NUM_ENCODER_TOKENS = 100
    mm_hashes_list = [["hash_test1"]]
    mm_positions = [[PlaceholderRange(offset=0, length=NUM_ENCODER_TOKENS)]]

    request = create_requests(
        num_requests=1,
        num_tokens=NUM_TOKENS,
        mm_hashes_list=mm_hashes_list,
        mm_positions=mm_positions,
    )[0]

    # Mock cache hit - encoder cache has_exists externally
    scheduler.ec_connector.has_cache_item = Mock(  # type: ignore[method-assign]
        return_value=True
    )
    scheduler.ec_connector.update_state_after_alloc = (  # type: ignore[method-assign]
        Mock(wraps=scheduler.ec_connector.update_state_after_alloc)
    )

    scheduler.add_request(request)
    output = scheduler.schedule()
    # Should schedule prompt tokens
    scheduled_tokens = output.num_scheduled_tokens[request.request_id]
    assert scheduled_tokens == NUM_TOKENS

    # Should called update_state_after_alloc for external load
    scheduler.ec_connector.update_state_after_alloc.assert_called_with(request, 0)

    # Encoder cache should contain mm items from request
    _assert_right_encoder_cache_allocated(scheduler, requests=[request])

    # ECConnector should carry metadata of request
    _assert_right_ec_connector_metadata(output, mm_features_list=request.mm_features)

    # Scheduled encoder input should be empty; no mm to compute
    _assert_right_encoder_inputs(output, expected_total_reqs=0)


@pytest.mark.parametrize("use_kv_connector", [False, True])
def test_ec_connector_cache_miss_fails_metadata_only_item(use_kv_connector):
    """An item with only placeholder metadata cannot be encoded locally.

    On an EC miss the request must finish with an error rather than hand the
    vision encoder an item with no pixels.
    """
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        enable_prefix_caching=True,
        use_kv_connector=use_kv_connector,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )
    request = create_requests(
        num_requests=1,
        num_tokens=200,
        mm_positions=[[PlaceholderRange(offset=0, length=100)]],
    )[0]
    grid = MultiModalFieldElem(
        data=torch.tensor([1, 10, 10]), field=MultiModalBatchedField()
    )
    request.mm_features[0].data = MultiModalKwargsItem({"image_grid_thw": grid})
    resolver = PlaceholderMetadataResolver(scheduler.vllm_config.model_config)
    resolver._cache["image"] = {"image_grid_thw"}
    scheduler._ec_metadata_resolver = resolver
    assert scheduler.ec_connector is not None
    scheduler.ec_connector.has_cache_item = Mock(return_value=False)  # type: ignore[method-assign]

    scheduler.add_request(request)
    output = scheduler.schedule()
    assert request.request_id not in output.num_scheduled_tokens
    assert not output.scheduled_encoder_inputs

    engine_core_outputs = scheduler.update_from_output(
        output, make_empty_encoder_model_runner_output(output)
    )
    assert request.status == RequestStatus.FINISHED_ERROR
    (error,) = engine_core_outputs[0].outputs
    assert error.request_id == request.request_id
    assert error.finish_reason == FinishReason.ERROR
    assert request.request_id not in scheduler.requests


def test_kv_consumer_without_kv_fails_metadata_only_item():
    """A KV consumer accepts metadata-only items because P's KV covers them.

    Without an EC connector, a prompt the KV does not cover (here, no KV at
    all, as after a recomputed load) must fail rather than reach the encoder.
    """
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        use_kv_connector=True,
        kv_role="kv_consumer",
    )
    assert scheduler.ec_connector is None
    request = create_requests(
        num_requests=1,
        num_tokens=200,
        mm_positions=[[PlaceholderRange(offset=0, length=100)]],
    )[0]
    grid = MultiModalFieldElem(
        data=torch.tensor([1, 10, 10]), field=MultiModalBatchedField()
    )
    request.mm_features[0].data = MultiModalKwargsItem({"image_grid_thw": grid})
    resolver = PlaceholderMetadataResolver(scheduler.vllm_config.model_config)
    resolver._cache["image"] = {"image_grid_thw"}
    scheduler._ec_metadata_resolver = resolver

    scheduler.add_request(request)
    output = scheduler.schedule()
    assert request.request_id not in output.num_scheduled_tokens
    assert not output.scheduled_encoder_inputs

    scheduler.update_from_output(output, make_empty_encoder_model_runner_output(output))
    assert request.status == RequestStatus.FINISHED_ERROR


@pytest.mark.parametrize("use_kv_connector", [False, True])
def test_ec_connector_cache_miss_computes_locally(use_kv_connector):
    """Test consumer can compute encoder locally when cache miss (fallback)."""
    # encoder cache itself if it doesn't receive it from external storage

    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        enable_prefix_caching=True,
        use_kv_connector=use_kv_connector,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )

    # Verify consumer role
    assert scheduler.ec_connector is not None
    assert not scheduler.ec_connector.is_producer

    # Create MM request
    request_mm_missed = create_requests(
        num_requests=1,
        num_tokens=200,  # Total (including 100 MM)
        mm_positions=[[PlaceholderRange(offset=0, length=100)]],  # 100 MM tokens
    )[0]

    # Mock cache miss - encoder cache doesn't exist externally
    scheduler.ec_connector.has_cache_item = Mock(  # type: ignore[method-assign]
        return_value=False
    )

    scheduler.add_request(request_mm_missed)
    output = scheduler.schedule()

    # SCHEDULER should decide to compute encoder locally (fallback)
    assert len(output.scheduled_new_reqs) == 1

    # Should schedule full prompt tokens
    scheduled_tokens = output.num_scheduled_tokens[request_mm_missed.request_id]
    assert scheduled_tokens == 200, (
        f"Expected 200 tokens on cache miss, got {scheduled_tokens}"
    )

    # Encoder cache should contain mm items from request
    _assert_right_encoder_cache_allocated(scheduler, requests=[request_mm_missed])

    # ECConnector should carry no metadata (missed cache)
    _assert_right_ec_connector_metadata(output, mm_features_list=[])

    # Scheduled encoder input contain mm for request_mm_missed
    _assert_right_encoder_inputs(
        output,
        requests=[request_mm_missed],
        expected_encoder_inputs=[[0]],  # index 0 of the mm item
        expected_total_reqs=1,
    )

    # Then MODEL_RUNNER will execute the encoder and cache the result


@pytest.mark.parametrize("use_kv_connector", [False, True])
def test_ec_connector_with_partial_cache_hit_multi_round(use_kv_connector):
    """Test consumer with partial cache hit (local & connector) with 2 requests."""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        enable_prefix_caching=True,
        use_kv_connector=use_kv_connector,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )
    assert scheduler.ec_connector is not None

    # Create MM request
    NUM_TOKENS_1 = 300  # NOTE: includes mm tokens
    NUM_ENCODER_TOKENS_1 = 50
    mm_hashes_list_1 = [["hash1_A", "hash1_B", "hash1_A", "hash1_F"]]
    mm_positions_1 = [
        [
            PlaceholderRange(offset=0, length=NUM_ENCODER_TOKENS_1),
            PlaceholderRange(offset=100, length=NUM_ENCODER_TOKENS_1),
            PlaceholderRange(offset=200, length=NUM_ENCODER_TOKENS_1),
            PlaceholderRange(offset=250, length=NUM_ENCODER_TOKENS_1),
        ]
    ]
    has_cache_item_result_map_1 = {"hash1_A": False, "hash1_B": True, "hash1_F": True}
    # Create request with 4 MM items, with 2 identical items
    request1 = create_requests(
        num_requests=1,
        num_tokens=NUM_TOKENS_1,
        mm_hashes_list=mm_hashes_list_1,
        mm_positions=mm_positions_1,
        max_tokens=1,  # For simplicity
    )[0]

    # Mock partial cache hit: 1st and 3rd missing, 2nd and 4th exist
    scheduler.ec_connector.has_cache_item = Mock(  # type: ignore[method-assign]
        side_effect=lambda hash_val: has_cache_item_result_map_1[hash_val]
    )
    scheduler.ec_connector.update_state_after_alloc = (  # type: ignore[method-assign]
        Mock(wraps=scheduler.ec_connector.update_state_after_alloc)
    )

    scheduler.add_request(request1)
    output = scheduler.schedule()

    # Should schedule all tokens
    scheduled_tokens = output.num_scheduled_tokens[request1.request_id]
    assert scheduled_tokens == NUM_TOKENS_1

    # Encoder cache should contain all mm items from request
    _assert_right_encoder_cache_allocated(scheduler, requests=[request1])

    # Should have called update_state_after_alloc for external load
    scheduler.ec_connector.update_state_after_alloc.assert_called()
    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # ECConnector should carry metadata for 2nd and 4th mm item
    _assert_right_ec_connector_metadata(
        output, mm_features_list=[request1.mm_features[1], request1.mm_features[3]]
    )

    # Should schedule ONLY 1 encoder input (index 0), no repeat for identical items
    _assert_right_encoder_inputs(
        output,
        requests=[request1],
        expected_encoder_inputs=[[0]],  # index 0 of the mm item ONLY
        expected_total_reqs=1,
    )

    # Simulate model execution 1 step
    model_output = ModelRunnerOutput(
        req_ids=[request1.request_id],
        sampled_token_ids=[[100]],
        # spec_token_ids=None,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_output)

    # request1 is finished after outputting 1 token
    # Finish request
    scheduler.finish_requests(request1.request_id, RequestStatus.FINISHED_LENGTH_CAPPED)

    # Create another request with 4 MM items
    NUM_TOKENS_2 = 400
    NUM_ENCODER_TOKENS_2 = 50
    mm_hashes_list_2 = [["hash1_C", "hash1_D", "hash1_E", "hash1_A"]]
    mm_positions_2 = [
        [
            PlaceholderRange(offset=0, length=NUM_ENCODER_TOKENS_2),
            PlaceholderRange(offset=100, length=NUM_ENCODER_TOKENS_2),
            PlaceholderRange(offset=200, length=NUM_ENCODER_TOKENS_2),
            PlaceholderRange(offset=250, length=NUM_ENCODER_TOKENS_2),
        ]
    ]
    has_cache_item_result_map_2 = {
        "hash1_C": True,
        "hash1_D": False,
        "hash1_E": False,
        "hash1_A": True,
    }
    request2 = create_requests(
        num_requests=1,
        num_tokens=NUM_TOKENS_2,
        mm_hashes_list=mm_hashes_list_2,
        mm_positions=mm_positions_2,
        max_tokens=1,  # For simplicity
    )[0]

    # Mock partial cache hit: only hash1_A and hash1_C exist in connector
    scheduler.ec_connector.has_cache_item = Mock(  # type: ignore[method-assign]
        side_effect=lambda hash_val: has_cache_item_result_map_2[hash_val]
    )

    scheduler.add_request(request2)
    output = scheduler.schedule()

    # Check
    # Should schedule all tokens
    scheduled_tokens = output.num_scheduled_tokens[request2.request_id]
    assert scheduled_tokens == 400

    # Encoder cache should contain all mm items from request2
    _assert_right_encoder_cache_allocated(scheduler, requests=[request2])

    # hash1_A should not be loaded from connector
    # since it's computed in last request & exist in local cache
    # Order of getting encoder cache should be: local cache -> connector-> compute
    # update_state_after_alloc is called for all paths:
    #   index 0 (hash1_C): connector hit → queued for load
    #   index 1 (hash1_D): cache miss → no-op inside connector
    #   index 2 (hash1_E): cache miss → no-op inside connector
    scheduler.ec_connector.update_state_after_alloc.assert_any_call(request2, 0)
    scheduler.ec_connector.update_state_after_alloc.assert_any_call(request2, 1)
    scheduler.ec_connector.update_state_after_alloc.assert_any_call(request2, 2)

    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # ECConnector should carry metadata for hash1_C only (index 0)
    _assert_right_ec_connector_metadata(
        output, mm_features_list=[request2.mm_features[0]]
    )

    # Should schedule 2 encoder input hash1_D and hash1_E (index 1, 2)
    _assert_right_encoder_inputs(
        output,
        requests=[request2],
        expected_encoder_inputs=[[1, 2]],
        expected_total_reqs=1,
    )


@pytest.mark.parametrize("cache_exist", ["local", "connector_only", "no_where"])
@pytest.mark.parametrize("use_kv_connector", [False, True])
def test_ec_connector_schedule_multiple_requests(cache_exist, use_kv_connector):
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_seqs=10,  # allow multiple requests
        max_num_batched_tokens=2048,
        enable_prefix_caching=True,
        use_kv_connector=use_kv_connector,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )
    assert scheduler.ec_connector is not None
    mm_hashes_list = [[f"hash_{i}"] for i in range(10)]
    mm_positions = [[PlaceholderRange(offset=i, length=100)] for i in range(10)]
    requests = create_requests(
        num_requests=10,
        num_tokens=200,
        mm_hashes_list=mm_hashes_list,
        mm_positions=mm_positions,
    )
    for request in requests:
        scheduler.add_request(request)

    # Set up to test different encoder cache existence scenario after preemption
    # Order of getting encoder cache should be: local cache -> connector-> compute
    scheduler.ec_connector.update_state_after_alloc = (  # type: ignore[method-assign]
        Mock(wraps=scheduler.ec_connector.update_state_after_alloc)
    )

    if cache_exist == "local":
        # Allocate cache to cache manager manually to mimic
        for req in requests:
            scheduler.encoder_cache_manager.allocate(req, 0)
    else:
        # Make sure local encoder cache empty
        scheduler.encoder_cache_manager.cached = {}

    if cache_exist == "connector_only":
        # Cache exist in ec_connector
        scheduler.ec_connector.has_cache_item = Mock(  # type: ignore[method-assign]
            return_value=True
        )
    elif cache_exist == "no_where":
        scheduler.ec_connector.has_cache_item = Mock(  # type: ignore[method-assign]
            return_value=False
        )

    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == len(requests)
    assert output.scheduled_cached_reqs.num_reqs == 0
    assert len(output.finished_req_ids) == 0
    for req_id, num_tokens in output.num_scheduled_tokens.items():
        assert num_tokens == len(requests[int(req_id)].prompt_token_ids)

    ## Encoder-cache-specific checks:
    # mm_hashes of requests exist in cache after scheduling for all scenario
    _assert_right_encoder_cache_allocated(scheduler, requests=requests)

    if cache_exist == "connector_only":
        scheduler.ec_connector.update_state_after_alloc.assert_called_with(
            requests[-1], 0
        )

        # Concat mm_features for the 10 requests together
        mm_features_list = [feature for req in requests for feature in req.mm_features]

        # Check metadata should contain mm data for all 10 requests
        _assert_right_ec_connector_metadata(output, mm_features_list=mm_features_list)
    elif cache_exist == "local":
        # Local cache hit: items never reach update_state_after_alloc
        scheduler.ec_connector.update_state_after_alloc.assert_not_called()
        _assert_right_ec_connector_metadata(output, mm_features_list=[])
    else:
        # no_where: called from encoder_inputs_to_schedule but no-op
        # inside connector (has_cache_item returns False)
        assert cache_exist == "no_where"
        scheduler.ec_connector.update_state_after_alloc.assert_called()
        _assert_right_ec_connector_metadata(output, mm_features_list=[])

    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # Should only schedule encoder input when cache is not found anywhere
    if cache_exist == "no_where":
        _assert_right_encoder_inputs(
            output,
            requests=requests,
            expected_encoder_inputs=[[0] for _ in range(10)],
            expected_total_reqs=10,
        )
    else:
        _assert_right_encoder_inputs(output, expected_total_reqs=0)


@pytest.mark.parametrize("use_kv_connector", [False, True])
def test_ec_connector_unable_to_allocate(use_kv_connector):
    """Test whether scheduler with ECConnector is able to handle
    unable to allocate (run out of blocks).
    """
    # Setup Scheduler With Mock External Cache Hit.
    BLOCK_SIZE = 4
    NUM_BLOCKS = 10
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        enable_prefix_caching=True,
        use_kv_connector=use_kv_connector,
        block_size=BLOCK_SIZE,
        num_blocks=NUM_BLOCKS,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )
    assert scheduler.ec_connector is not None

    # Mock ec_connector load external cache behavior
    scheduler.ec_connector.has_cache_item = Mock(  # type: ignore[method-assign]
        return_value=True
    )
    scheduler.ec_connector.update_state_after_alloc = (  # type: ignore[method-assign]
        Mock(wraps=scheduler.ec_connector.update_state_after_alloc)
    )

    # Create two requests. The second request will not be able to
    # allocate slots because it will not have enough blocks.
    NUM_REQUESTS = 2
    NUM_TOKENS = (NUM_BLOCKS // 2 + 1) * BLOCK_SIZE
    MAX_TOKENS = 2
    requests = create_requests(
        num_requests=NUM_REQUESTS,
        num_tokens=NUM_TOKENS,
        mm_hashes_list=[["hash_1"], ["hash_2"]],
        mm_positions=[
            [PlaceholderRange(offset=1, length=10)] for _ in range(NUM_REQUESTS)
        ],
        max_tokens=MAX_TOKENS,
        block_size=BLOCK_SIZE,
    )
    req_ids = []
    for request in requests:
        scheduler.add_request(request)
        req_ids.append(request.request_id)

    # Setup MODEL_RUNNER_OUTPUT to be run in _step_until_done later
    MODEL_RUNNER_OUTPUT = ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[1000]] * len(req_ids),
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    # Just one request should be running.
    output = scheduler.schedule()
    scheduled_tokens = output.num_scheduled_tokens[scheduler.running[0].request_id]
    assert scheduled_tokens == NUM_TOKENS
    assert len(scheduler.running) == 1
    assert len(scheduler.waiting) == 1

    # Should have called update_state_after_alloc for external load
    scheduler.ec_connector.update_state_after_alloc.assert_called_with(
        scheduler.running[0], 0
    )
    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # All memory should be freed, with one request waiting.
    _step_until_done(scheduler, output, MODEL_RUNNER_OUTPUT)
    assert scheduler.kv_cache_manager.get_num_free_blocks() == NUM_BLOCKS - 1
    assert len(scheduler.running) == 0
    assert len(scheduler.waiting) == 1

    # Just one request should be running.
    output = scheduler.schedule()
    scheduled_tokens = output.num_scheduled_tokens[scheduler.running[0].request_id]
    assert scheduled_tokens == NUM_TOKENS
    assert len(scheduler.running) == 1
    assert len(scheduler.waiting) == 0

    # update_state_after_alloc should be called for loading external cache
    scheduler.ec_connector.update_state_after_alloc.assert_called_with(
        scheduler.running[0], 0
    )
    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # All memory should be freed, with no requests waiting / running.
    _step_until_done(scheduler, output, MODEL_RUNNER_OUTPUT)
    assert scheduler.kv_cache_manager.get_num_free_blocks() == NUM_BLOCKS - 1
    assert len(scheduler.running) == 0
    assert len(scheduler.waiting) == 0


@pytest.mark.parametrize("cache_exist", ["local", "connector_only", "no_where"])
@pytest.mark.parametrize("use_kv_connector", [False, True])
def test_priority_scheduling_ec_connector_preemption_and_resumption(
    cache_exist, use_kv_connector
):
    """Test that priority scheduling preempts lower priority requests
    when out of KV cache space."""
    # Create scheduler with very limited memory to force preemption
    scheduler = create_scheduler_with_priority(
        model="llava-hf/llava-1.5-7b-hf",
        enable_prefix_caching=True,
        max_num_seqs=2,  # allow multiple requests
        # kv connector should not effect test results
        use_kv_connector=use_kv_connector,
        num_blocks=15,  # can hold 244 tokens with 14 blocks (first block is null)
        block_size=16,  # standard block size
        use_ec_connector=True,
        ec_role="ec_consumer",
    )
    assert scheduler.ec_connector is not None

    # Mock cache hit: Both cache exist in connector (at E->PD initially)
    scheduler.ec_connector.has_cache_item = Mock(  # type: ignore[method-assign]
        return_value=True
    )
    scheduler.ec_connector.update_state_after_alloc = (  # type: ignore[method-assign]
        Mock(wraps=scheduler.ec_connector.update_state_after_alloc)
    )

    # Create a request and schedule it (and to be preempted)
    request_low = create_requests_with_priority(
        num_requests=1,
        priorities=[1],
        arrival_times=[0.0],
        num_tokens=94,
        mm_hashes_list=[["hash_low"]],
        # NOTE: this test only preempt the last block.
        # Setting mm_position at the last block can force to recompute encoding
        mm_positions=[[PlaceholderRange(offset=82, length=10)]],
        starting_idx=0,
    )[0]
    scheduler.add_request(request_low)
    # 1st schedule
    output = scheduler.schedule()

    assert len(output.scheduled_new_reqs) == 1
    scheduled_tokens = output.num_scheduled_tokens[request_low.request_id]
    assert scheduled_tokens == 94
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 1

    ## Encoder-cache-specific checks:
    # Encoder cache should contain mm items from request
    _assert_right_encoder_cache_allocated(scheduler, requests=[request_low])

    # Verify update_state_after_alloc called (external load)
    scheduler.ec_connector.update_state_after_alloc.assert_called_with(request_low, 0)
    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # ECConnector should carry metadata of request
    _assert_right_ec_connector_metadata(
        output, mm_features_list=request_low.mm_features
    )

    # Scheduled encoder input should be empty; no mm to compute
    _assert_right_encoder_inputs(output, expected_total_reqs=0)

    # Simulate model execution - 1st decode
    model_output = ModelRunnerOutput(
        req_ids=[request_low.request_id],
        sampled_token_ids=[[100]],
        # spec_token_ids=None,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_output)

    # Create a high priority request and schedule it
    request_high = create_requests_with_priority(
        num_requests=1,
        priorities=[0],
        arrival_times=[1.0],
        num_tokens=128,
        mm_hashes_list=[["hash_high"]],
        mm_positions=[[PlaceholderRange(offset=1, length=10)]],
        max_tokens=2,
        starting_idx=1,
    )[0]
    scheduler.add_request(request_high)
    # 2nd schedule
    output = scheduler.schedule()

    # KV cache should be full at this point
    assert scheduler.kv_cache_manager.get_num_free_blocks() == 0
    assert len(output.scheduled_new_reqs) == 1
    assert output.scheduled_cached_reqs.num_reqs == 1
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 2

    ## Encoder-cache-specific checks:
    # Encoder cache should contain mm items from request
    _assert_right_encoder_cache_allocated(scheduler, requests=[request_high])

    # Verify update_state_after_alloc called (external load)
    scheduler.ec_connector.update_state_after_alloc.assert_called_with(request_high, 0)
    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # ECConnector should carry metadata of request
    _assert_right_ec_connector_metadata(
        output, mm_features_list=request_high.mm_features
    )

    # Scheduled encoder input should be empty; no mm to compute
    _assert_right_encoder_inputs(output, expected_total_reqs=0)

    # Simulate model execution - 2nd decode
    requests = [request_low, request_high]
    model_output = ModelRunnerOutput(
        req_ids=[req.request_id for req in requests],
        sampled_token_ids=[[100] for _ in requests],
        # spec_token_ids=None,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_output)

    # 3rd schedule - - this should trigger preemption
    # req_low needs 96 tokens = 6 blocks
    # req_high needs 129 tokens = 9 blocks
    # so doesn't fit in 14 blocks.
    output = scheduler.schedule()

    # Should have preempted req_low
    assert len(output.scheduled_new_reqs) == 0
    assert output.scheduled_cached_reqs.num_reqs == 1
    assert output.scheduled_cached_reqs.req_ids[0] == request_high.request_id
    assert scheduler.requests[request_low.request_id].status == RequestStatus.PREEMPTED
    assert len(scheduler.waiting) == 1
    assert len(scheduler.running) == 1

    ## Encoder-cache-specific checks:
    # request_high is in decode phase now
    # ECConnector should carry no metadata
    _assert_right_ec_connector_metadata(output, mm_features_list=[])

    # Scheduled encoder input should be empty; no mm to compute
    _assert_right_encoder_inputs(output, expected_total_reqs=0)

    # Simulate model execution - 3rd decode, after req_low was preempted
    requests = [request_low, request_high]
    model_output = ModelRunnerOutput(
        req_ids=[req.request_id for req in requests],
        sampled_token_ids=[[100], [100, 200]],
        # spec_token_ids=None,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    # Finish the requests to make room for the preempted requests to resume
    # req_high is finished after outputting 2 tokens
    scheduler.update_from_output(output, model_output)
    scheduler.finish_requests(
        request_high.request_id, RequestStatus.FINISHED_LENGTH_CAPPED
    )

    # Set up to test different encoder cache existence scenario after preemption
    # Order of getting encoder cache should be: local cache -> connector-> compute
    # By default, the cache should still exist in local in this test case
    if cache_exist != "local":
        # Make local encoder cache empty
        scheduler.encoder_cache_manager.cached = {}

    if cache_exist == "connector_only":
        # Cache exist in ec_connector
        scheduler.ec_connector.has_cache_item = Mock(  # type: ignore[method-assign]
            return_value=True
        )
    elif cache_exist == "no_where":
        scheduler.ec_connector.has_cache_item = Mock(  # type: ignore[method-assign]
            return_value=False
        )

    # 4th Schedule - this should trigger req_low resumption from waiting
    output = scheduler.schedule()
    scheduled_cached_reqs = output.scheduled_cached_reqs

    assert scheduled_cached_reqs.num_reqs == 0
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 1

    # The resumed request is emitted as a NewRequestData, carrying its full
    # token ids in prefill_token_ids.
    assert len(output.scheduled_new_reqs) == 1
    new_req = output.scheduled_new_reqs[0]
    assert new_req.req_id == request_low.request_id
    ## Resumed tokens include 94 prompt tokens and 2 decoded tokens
    assert len(new_req.prefill_token_ids) == 96
    assert new_req.prefill_token_ids[95] == 100
    assert scheduler.running[0].request_id == request_low.request_id
    assert request_high.request_id in output.finished_req_ids

    ## Encoder-cache-specific checks:
    # mm_hash of request_low exists in cache after scheduling for all scenario
    _assert_right_encoder_cache_allocated(scheduler, requests=[request_low])

    if cache_exist == "connector_only":
        scheduler.ec_connector.update_state_after_alloc.assert_called_with(
            request_low, 0
        )
        _assert_right_ec_connector_metadata(
            output, mm_features_list=request_low.mm_features
        )
    elif cache_exist == "local":
        scheduler.ec_connector.update_state_after_alloc.assert_not_called()
        _assert_right_ec_connector_metadata(output, mm_features_list=[])
    else:
        assert cache_exist == "no_where"
        scheduler.ec_connector.update_state_after_alloc.assert_called_with(
            request_low, 0
        )
        _assert_right_ec_connector_metadata(output, mm_features_list=[])

    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # Should only schedule encoder input when cache is not found anywhere
    if cache_exist == "no_where":
        _assert_right_encoder_inputs(
            output,
            requests=[request_low],
            expected_encoder_inputs=[[0]],
            expected_total_reqs=1,
        )
    else:
        _assert_right_encoder_inputs(output, expected_total_reqs=0)


@pytest.mark.parametrize("image_offset", [0, 4], ids=["waiting", "running"])
def test_ec_cpu_load_survives_local_save(image_offset):
    # The LLaVA CPU cache holds exactly one FP16 image embedding.
    ec_config = ECTransferConfig(
        ec_connector="ECCPUConnector",
        ec_role="ec_both",
        ec_connector_extra_config={"ec_cpu_bytes": 4096 * 2},
    )
    ec_config.mm_encoder_output_widths = {"image": 4096}
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_seqs=1,
        max_model_len=64,
        max_num_batched_tokens=4,
        use_ec_connector=ec_config,
    )
    scheduler.max_num_encoder_input_tokens = 1
    (request,) = create_requests(
        num_requests=1,
        num_tokens=8,
        mm_hashes_list=[["cold", "hit"]],
        mm_positions=[
            [
                PlaceholderRange(offset=image_offset, length=1),
                PlaceholderRange(offset=image_offset + 1, length=1),
            ]
        ],
    )
    try:
        connector = scheduler.get_ec_connector()
        assert connector is not None
        connector.update_state_after_alloc(request, 1)
        prime = scheduler.schedule().ec_connector_metadata
        assert isinstance(prime, ECCPUConnectorMetadata)
        connector.update_connector_output(
            ECConnectorOutput(
                ec_connector_worker_meta=ECCPUWorkerMetadata(completed_saves=["hit"])
            )
        )
        scheduler.add_request(request)
        if image_offset:
            assert scheduler.schedule().num_scheduled_tokens[request.request_id] == 4

        output = scheduler.schedule()
        assert output.scheduled_encoder_inputs == {request.request_id: [0]}
        meta = output.ec_connector_metadata
        assert isinstance(meta, ECCPUConnectorMetadata)
        assert meta.loads["hit"][1] == prime.saves["hit"]
        assert not meta.saves
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("use_kv_connector", [False, True])
def test_ec_connector_allocate_encoder_tokens_with_external_load(use_kv_connector):
    """Scenario:
      - Encoder cache size: 32
      - Request A: 1 feature (12 tokens) → NOT cached remotely.
      - Request B: 3 features (3 x 10 tokens) → ALL cached remotely.

    Steps:
      1. Schedule Request A (locally uses 12 tokens).
      2. Schedule Request B (remote cache) - only schedule 1st and 2nd
      3. Free A's cache, then schedule B again (continuation) - schedule 3rd image
    """
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=1024,
        enable_prefix_caching=True,
        use_kv_connector=use_kv_connector,
        block_size=16,
        num_blocks=11,  # Can hold 160 tokens (first block is null)
        use_ec_connector=True,
        ec_role="ec_consumer",
    )
    assert scheduler.ec_connector is not None

    # Limit the number of available slots of EncoderCacheManager
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=32)

    # Create MM request1
    NUM_TOKENS_1 = 50  # NOTE: includes mm tokens
    NUM_ENCODER_TOKENS_1 = 12
    # The first request uses the whole step's local encoder compute budget.
    scheduler.max_num_encoder_input_tokens = NUM_ENCODER_TOKENS_1
    mm_hashes_list_1 = [["hash1_1"]]
    mm_positions_1 = [[PlaceholderRange(offset=0, length=NUM_ENCODER_TOKENS_1)]]

    request1 = create_requests(
        num_requests=1,
        num_tokens=NUM_TOKENS_1,
        mm_hashes_list=mm_hashes_list_1,
        mm_positions=mm_positions_1,
        max_tokens=1,  # For simplicity
        req_ids=["req1"],
    )[0]

    # Create MM request1 with 3 MM items
    NUM_TOKENS_2 = 40
    NUM_ENCODER_TOKENS_2 = 10
    mm_hashes_list_2 = [["hash2_1", "hash2_2", "hash2_3"]]
    mm_positions_2 = [
        [
            PlaceholderRange(offset=0, length=NUM_ENCODER_TOKENS_2),
            PlaceholderRange(offset=12, length=NUM_ENCODER_TOKENS_2),
            PlaceholderRange(offset=24, length=NUM_ENCODER_TOKENS_2),
        ]
    ]

    request2 = create_requests(
        num_requests=1,
        num_tokens=NUM_TOKENS_2,
        mm_hashes_list=mm_hashes_list_2,
        mm_positions=mm_positions_2,
        max_tokens=10,
        req_ids=["req2"],
    )[0]

    # Mock cache hit: MM of request1 NOT cached remotely, request2 cached remotely
    scheduler.ec_connector.has_cache_item = Mock(  # type: ignore[method-assign]
        side_effect=lambda hash_value: hash_value in mm_hashes_list_2[0]
    )
    scheduler.ec_connector.update_state_after_alloc = (  # type: ignore[method-assign]
        Mock(wraps=scheduler.ec_connector.update_state_after_alloc)
    )

    scheduler.add_request(request1)
    scheduler.add_request(request2)
    output = scheduler.schedule()

    # Now, since encoder cache manager can only store 32 tokens
    # It should allocated mm item hash1_1, hash2_1 and hash2_2
    scheduled_tokens = output.num_scheduled_tokens[request1.request_id]
    assert scheduled_tokens == NUM_TOKENS_1
    assert scheduler.get_num_unfinished_requests() == 2

    # Encoder cache should contain mm item from request1
    _assert_right_encoder_cache_allocated(
        scheduler, hashes_to_check=["hash1_1", "hash2_1", "hash2_2"]
    )

    # request2's 2nd mm item is the last call of update_state_after_alloc
    scheduler.ec_connector.update_state_after_alloc.assert_called_with(request2, 1)
    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # ECConnector should carry metadata of hash2_1 and hash2_2 ONLY
    _assert_right_ec_connector_metadata(
        output, mm_features_list=[request2.mm_features[0], request2.mm_features[1]]
    )

    # Should schedule ONLY 1 encoder input
    _assert_right_encoder_inputs(
        output,
        requests=[request1],
        expected_encoder_inputs=[[0]],  # index 0 of the mm item of request1
        expected_total_reqs=1,
    )

    # Simulate model execution 1 step
    model_output = ModelRunnerOutput(
        req_ids=[request1.request_id, request2.request_id],
        sampled_token_ids=[[100], [121]],
        # spec_token_ids=None,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(output, model_output)

    # request1 is finished after outputting 1 token
    # Finish request
    scheduler.finish_requests(request1.request_id, RequestStatus.FINISHED_LENGTH_CAPPED)
    assert scheduler.get_num_unfinished_requests() == 1

    # Schedule again; Now request1's encoder cache should be freed
    # -> hash2_3 can be scheduled and allocated
    output = scheduler.schedule()

    # Check
    # Should schedule all tokens
    scheduled_tokens = output.num_scheduled_tokens[request2.request_id]
    print(f"Hero: scheduled_tokens for req2: {scheduled_tokens}")
    print(f"hero: num_scheduled_tokens 2: {output.num_scheduled_tokens}")

    # Encoder cache should contain all mm items from request2
    _assert_right_encoder_cache_allocated(scheduler, requests=[request2])

    # request2's 3rd mm item is the ONLY call of update_state_after_alloc
    scheduler.ec_connector.update_state_after_alloc.assert_called_with(request2, 2)
    scheduler.ec_connector.update_state_after_alloc.assert_called_once()

    scheduler.ec_connector.update_state_after_alloc.reset_mock()

    # ECConnector should carry metadata for hash2_3 ONLY
    _assert_right_ec_connector_metadata(
        output, mm_features_list=[request2.mm_features[2]]
    )

    # Should schedule no encoder input
    _assert_right_encoder_inputs(
        output,
        expected_total_reqs=0,
    )


def _save_example_encoder_caches(config: ECTransferConfig, *identifiers: str) -> None:
    producer_config = dataclasses.replace(config, ec_role="ec_both")
    producer = ECExampleConnector(
        VllmConfig(ec_transfer_config=producer_config),
        ECConnectorRole.WORKER,
    )
    for identifier in identifiers:
        producer.save_caches({identifier: torch.zeros(1)}, identifier)


@pytest.mark.parametrize("case", ["waiting-kv", "running-kv", "full-prefill"])
def test_deferred_external_hit_preserves_encoder_cache(tmp_path, case):
    running = case == "running-kv"
    full_prefill = case == "full-prefill"
    ec_config = ECTransferConfig(
        ec_connector="ECExampleConnector",
        ec_role="ec_consumer",
        ec_connector_extra_config={"shared_storage_path": str(tmp_path)},
    )
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_seqs=2,
        max_model_len=64,
        max_num_batched_tokens=64 if full_prefill else 32,
        enable_chunked_prefill=not full_prefill,
        long_prefill_token_threshold=16,
        num_blocks=2 if case == "waiting-kv" else 4,
        block_size=16,
        use_ec_connector=ec_config,
    )
    try:
        scheduler.max_num_encoder_input_tokens = 1
        manager = EncoderCacheManager(cache_size=2, enable_events=True)
        scheduler.encoder_cache_manager = manager
        image_offset = 16 if running else 0
        mm_hashes = [["warm"], ["cold"], ["external"]]
        mm_positions = [
            [PlaceholderRange(offset=image_offset, length=1)] for _ in range(3)
        ]
        if full_prefill:
            # KV has room, but a later cold input prevents full prefill.
            mm_hashes[2].append("other-cold")
            mm_positions[2].append(PlaceholderRange(offset=1, length=1))
        warm, cold, external = create_requests(
            num_requests=3,
            num_tokens=image_offset + 4,
            req_ids=["warm", "cold", "external"],
            mm_hashes_list=mm_hashes,
            mm_positions=mm_positions,
        )
        manager.allocate(warm, 0)
        manager.free(warm)
        manager.take_events()

        _save_example_encoder_caches(ec_config, "external")
        scheduler.add_request(cold)
        scheduler.add_request(external)
        if running:
            assert scheduler.schedule().num_scheduled_tokens == {
                "cold": 16,
                "external": 16,
            }

        output = scheduler.schedule()

        assert output.num_scheduled_tokens == {"cold": 4}
        assert output.scheduled_encoder_inputs == {"cold": [0]}
        assert output.free_encoder_mm_hashes == []
        assert output.encoder_cache_events == [ECStored(["cold"], "GPU")]
        assert manager.get_cached_num_encoder_embeds(warm, 0) == 1
    finally:
        scheduler.shutdown()


def test_same_step_preemption_refunds_encoder_compute_budget():
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        scheduling_policy="priority",
        max_model_len=64,
        max_num_batched_tokens=64,
        long_prefill_token_threshold=16,
        num_blocks=9,
        block_size=16,
    )
    scheduler.max_num_encoder_input_tokens = 2
    anchor, victim, urgent, later = create_requests(
        4,
        num_tokens=36,
        req_ids=["anchor", "victim", "urgent", "later"],
        mm_positions=[
            [],
            [PlaceholderRange(offset=32, length=1)],
            [PlaceholderRange(offset=16, length=1)],
            [PlaceholderRange(offset=16, length=1)],
        ],
    )
    victim.priority = 10
    scheduler.add_request(anchor)
    scheduler.add_request(victim)
    scheduler.schedule()
    scheduler.add_request(urgent)
    scheduler.add_request(later)
    scheduler.schedule()

    # All three images are due. Making KV space for urgent cancels victim's
    # encode, leaving enough compute for both urgent and later this step.
    out = scheduler.schedule()
    assert out.preempted_req_ids == {"victim"}
    assert out.scheduled_encoder_inputs == {"urgent": [0], "later": [0]}


@pytest.mark.parametrize("case", ["restore", "reuse-capacity", "shared-load"])
def test_same_step_preemption_preserves_needed_encoder_loads(tmp_path, case):
    num_blocks = {"restore": 8, "reuse-capacity": 9, "shared-load": 10}[case]
    ec_config = ECTransferConfig(
        ec_connector="ECExampleConnector",
        ec_role="ec_consumer",
        ec_connector_extra_config={"shared_storage_path": str(tmp_path)},
    )
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_model_len=64,
        max_num_batched_tokens=64,
        long_prefill_token_threshold=16,
        num_blocks=num_blocks,
        scheduling_policy="priority",
        use_ec_connector=ec_config,
    )
    try:
        scheduler.max_num_encoder_input_tokens = 1
        manager = EncoderCacheManager(cache_size=2, enable_events=True)
        scheduler.encoder_cache_manager = manager
        warm, cold, victim, urgent = create_requests(
            4,
            num_tokens=36,
            req_ids=["warm", "cold", "victim", "urgent"],
            mm_hashes_list=[["warm"], ["cold"], ["external"], []],
            mm_positions=[[PlaceholderRange(offset=32, length=1)]] * 3 + [[]],
        )
        victim.priority = 10
        manager.allocate(warm, 0)
        manager.free(warm)
        manager.take_events()
        _save_example_encoder_caches(ec_config, "external", "later")

        scheduler.add_request(cold)
        scheduler.add_request(victim)
        assert scheduler.schedule().num_scheduled_tokens == {"cold": 16, "victim": 16}

        next_requests = [urgent]
        if case != "restore":
            later_hash = "external" if case == "shared-load" else "later"
            (later,) = create_requests(
                1,
                num_tokens=36,
                req_ids=["later"],
                mm_hashes_list=[[later_hash]],
                mm_positions=[[PlaceholderRange(offset=16, length=1)]],
            )
            if case == "shared-load":
                next_requests.insert(0, later)
            else:
                next_requests.append(later)
        for request in next_requests:
            scheduler.add_request(request)
        assert scheduler.schedule().num_scheduled_tokens == {
            request.request_id: 16 for request in [cold, victim, *next_requests]
        }

        output = scheduler.schedule()
        assert output.preempted_req_ids == {"victim"}
        assert output.num_scheduled_tokens == {
            "cold": 4,
            **{request.request_id: 16 for request in next_requests},
        }
        assert output.scheduled_encoder_inputs == {"cold": [0]}
        meta = output.ec_connector_metadata
        assert isinstance(meta, ECExampleConnectorMetadata)
        expected_loads = {
            "restore": [],
            "reuse-capacity": ["later"],
            "shared-load": ["external"],
        }[case]
        assert [item.mm_hash for item in meta.mm_datas] == expected_loads
        assert output.free_encoder_mm_hashes == ([] if case == "restore" else ["warm"])
        if case == "restore":
            assert output.encoder_cache_events == [ECStored(["cold"], "GPU")]
            assert manager.get_cached_num_encoder_embeds(warm, 0) == 1
    finally:
        scheduler.shutdown()


def test_ec_cpu_saves_wait_for_final_priority_batch():
    ec_config = ECTransferConfig(
        ec_connector="ECCPUConnector",
        ec_role="ec_both",
        ec_connector_extra_config={"ec_cpu_bytes": 2 * 4096 * 2},
    )
    ec_config.mm_encoder_output_widths = {"image": 4096}
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_model_len=64,
        max_num_batched_tokens=64,
        long_prefill_token_threshold=20,
        num_blocks=9,
        block_size=16,
        scheduling_policy="priority",
        use_ec_connector=ec_config,
    )
    try:
        scheduler.max_num_encoder_input_tokens = 1
        (victim,) = create_requests(
            1,
            num_tokens=56,
            req_ids=["victim"],
            mm_hashes_list=[["cold", "hit"]],
            mm_positions=[[PlaceholderRange(41, 1), PlaceholderRange(48, 1)]],
        )
        victim.priority = 10
        (anchor,) = create_requests(1, num_tokens=20, req_ids=["anchor"])
        (urgent,) = create_requests(1, num_tokens=36, req_ids=["urgent"])
        connector = scheduler.get_ec_connector()
        assert connector is not None
        connector.update_state_after_alloc(victim, 1)
        prime = scheduler.schedule().ec_connector_metadata
        assert isinstance(prime, ECCPUConnectorMetadata)
        assert "hit" in prime.saves
        connector.update_connector_output(
            ECConnectorOutput(
                ec_connector_worker_meta=ECCPUWorkerMetadata(completed_saves=["hit"])
            )
        )

        scheduler.add_request(anchor)
        scheduler.add_request(victim)
        output = scheduler.schedule()
        assert output.num_scheduled_tokens == {"anchor": 20, "victim": 20}
        _model_output(scheduler, output, [[100], []])
        scheduler.add_request(urgent)
        output = scheduler.schedule()
        assert output.num_scheduled_tokens == {"anchor": 1, "victim": 20, "urgent": 20}
        _model_output(scheduler, output, [[100], [], []])

        output = scheduler.schedule()

        assert output.preempted_req_ids == {"victim"}
        assert output.num_scheduled_tokens == {"anchor": 1, "urgent": 16}
        assert not output.scheduled_encoder_inputs
        meta = output.ec_connector_metadata
        assert isinstance(meta, ECCPUConnectorMetadata)
        assert not meta.saves
        assert not meta.loads
        assert not connector.has_pending_push_work()

        _model_output(scheduler, output, [[100], [100]])
        scheduler.finish_requests(("anchor", "urgent"), RequestStatus.FINISHED_ABORTED)
        output = scheduler.schedule()

        assert output.scheduled_encoder_inputs == {"victim": [0]}
        meta = output.ec_connector_metadata
        assert isinstance(meta, ECCPUConnectorMetadata)
        assert set(meta.saves) == {"cold"}
        assert meta.loads["hit"][1] == prime.saves["hit"]
    finally:
        scheduler.shutdown()


# ==============================================================================
# EPD (Encoder-Prefill-Decode) Encoder-cache-specific tests end
# ==============================================================================


def test_prepend_skipped_requests_order():
    scheduler = create_scheduler(max_num_seqs=1, use_kv_connector=True)
    requests = create_requests(num_requests=4)
    for request in requests:
        scheduler.add_request(request)

    # 4 requests waiting, capture their order
    expected_waiting_reqs = list(scheduler.waiting)

    # simulate first 2 waiting requests are waiting for remote KVs
    for req in expected_waiting_reqs[:2]:
        req.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.waiting.remove_requests(expected_waiting_reqs[:2])
    for req in expected_waiting_reqs[:2]:
        scheduler.kv_holding_waiting.add_request(req)

    # schedule step
    # expect the first 2 waiting to be skipped, the third running,
    # and the fourth waiting
    scheduler.schedule()

    # pop the third request which is expected to be running
    expected_waiting_reqs.pop(2)

    # verify waiting order is preserved, with the KV-holding requests first
    waiting_reqs = list(scheduler.kv_holding_waiting) + list(scheduler.waiting)
    assert waiting_reqs == expected_waiting_reqs


def test_remote_kv_promotion_drains_before_grammar_prefix():
    scheduler = create_scheduler(max_num_seqs=1)
    scheduler.connector = Mock()
    scheduler.connector.get_num_new_matched_tokens.return_value = (0, False)

    requests = create_requests(num_requests=4)
    req_grammar_1, req_grammar_2, req_remote, req_tail = requests

    # simulate two structured-output grammar requests at the waiting head
    # that become ready now.
    req_grammar_1.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    req_grammar_1.structured_output_request = Mock(grammar=object())
    req_grammar_2.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    req_grammar_2.structured_output_request = Mock(grammar=object())

    # simulate a remote-KV request that is ready to be promoted now. Parked
    # loads hold KV blocks, so they drain ahead of the grammar requests.
    req_remote.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    for request in requests:
        scheduler.add_request(request)
    assert list(scheduler.kv_holding_waiting) == [req_remote]
    scheduler.finished_recving_kv_req_ids.add(req_remote.request_id)
    scheduler._update_waiting_for_remote_kv = Mock()  # type: ignore[method-assign]

    output = scheduler.schedule()

    assert output.scheduled_new_reqs
    assert output.scheduled_new_reqs[0].req_id == req_remote.request_id
    waiting_req_ids = [req.request_id for req in scheduler.waiting]
    assert waiting_req_ids == [
        req_grammar_1.request_id,
        req_grammar_2.request_id,
        req_tail.request_id,
    ]


def test_fcfs_mixed_blocked_types_remote_load_drains_first():
    scheduler = create_scheduler(max_num_batched_tokens=20)
    scheduler._update_waiting_for_remote_kv = Mock()  # type: ignore[method-assign]

    mk_req = lambda req_id, num_tokens=1: create_requests(  # noqa: E731
        num_requests=1, num_tokens=num_tokens, req_ids=[req_id]
    )[0]
    req_grammar, req_remote, req_stream = (
        mk_req("grammar"),
        mk_req("remote"),
        mk_req("stream"),
    )
    req_regular, req_tail = mk_req("regular", 20), mk_req("tail")
    req_grammar.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    req_grammar.structured_output_request = Mock(grammar=None)
    req_remote.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    req_stream.status = RequestStatus.WAITING_FOR_STREAMING_REQ

    for req in (req_grammar, req_remote, req_stream, req_regular, req_tail):
        scheduler.add_request(req)
    scheduler.schedule()
    assert list(scheduler.waiting) == [req_grammar, req_stream, req_tail]
    assert list(scheduler.kv_holding_waiting) == [req_remote]

    scheduler.finish_requests(req_regular.request_id, RequestStatus.FINISHED_ABORTED)
    assert not scheduler.running

    req_grammar.structured_output_request = Mock(grammar=object())
    scheduler.finished_recving_kv_req_ids.add(req_remote.request_id)
    req_stream.status = RequestStatus.WAITING

    second_output = scheduler.schedule()
    expected_order = [
        req_remote.request_id,
        req_grammar.request_id,
        req_stream.request_id,
        req_tail.request_id,
    ]
    assert [req.req_id for req in second_output.scheduled_new_reqs] == expected_order
    assert [req.request_id for req in scheduler.running] == expected_order
    scheduler._update_waiting_for_remote_kv.assert_called_once_with(req_remote)


def test_abort_request_waiting_for_remote_kvs():
    scheduler = create_scheduler(use_kv_connector=True)

    # add a single request
    request = create_requests(num_requests=1)[0]
    scheduler.add_request(request)

    # set request to waiting for remote KVs, and abort it
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.finish_requests((request.request_id,), RequestStatus.FINISHED_ABORTED)
    assert request.status == RequestStatus.FINISHED_ABORTED

    # verify request is not deleted
    assert request.request_id in scheduler.requests

    # finish recving request
    scheduler_output = scheduler.schedule()
    model_runner_output = ModelRunnerOutput(
        req_ids=[],
        kv_connector_output=KVConnectorOutput(finished_recving={request.request_id}),
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)

    # assert request is deleted
    assert request.request_id not in scheduler.requests
    assert not scheduler.finished_recving_kv_req_ids


def test_abort_request_finished_recving():
    scheduler = create_scheduler(use_kv_connector=True)

    # add a single request
    request = create_requests(num_requests=1)[0]
    scheduler.add_request(request)

    # set request to waiting for remote KVs, finished but not yet updated
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.finished_recving_kv_req_ids.add(request.request_id)

    # abort request
    scheduler.finish_requests((request.request_id,), RequestStatus.FINISHED_ABORTED)
    assert request.status == RequestStatus.FINISHED_ABORTED

    # verify request is deleted
    assert request.request_id not in scheduler.requests
    assert not scheduler.finished_recving_kv_req_ids


@pytest.mark.parametrize("reported_by", ["worker", "scheduler"])
def test_delayed_kv_connector_free_keeps_scheduler_active(reported_by, monkeypatch):
    scheduler = create_scheduler(use_kv_connector=True)
    queued_request, request = create_requests(
        num_requests=2, req_ids=["queued", "finished"]
    )
    scheduler.add_request(queued_request)

    assert not scheduler.has_finished_requests()

    request.status = RequestStatus.FINISHED_STOPPED
    scheduler.requests[request.request_id] = request
    scheduler.finished_req_ids = set()

    assert scheduler.has_finished_requests()
    assert scheduler.has_requests()

    scheduler_output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        scheduled_encoder_inputs={},
        scheduled_spec_decode_tokens={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )
    finished_sending = {request.request_id}
    if reported_by == "worker":
        model_runner_output = ModelRunnerOutput(
            req_ids=[],
            kv_connector_output=KVConnectorOutput(finished_sending=finished_sending),
        )
    else:
        model_runner_output = EMPTY_MODEL_RUNNER_OUTPUT
        monkeypatch.setattr(
            scheduler.connector,
            "update_connector_output",
            lambda output: setattr(output, "finished_sending", finished_sending),
        )

    scheduler.update_from_output(scheduler_output, model_runner_output)

    assert request.request_id not in scheduler.requests
    assert not scheduler.has_finished_requests()


def test_scheduler_kv_connector_stats():
    """Test worker-side, scheduler-side, and combined KV connector stats."""

    class GenericKVConnectorStats(KVConnectorStats):
        def reset(self):
            self.data = {}

        def aggregate(self, other: KVConnectorStats) -> KVConnectorStats:
            self.data.update(other.data)
            return self

        def reduce(self) -> dict[str, int | float]:
            return {}

        def is_empty(self) -> bool:
            return not self.data

    test_cases = (
        ({"worker": 1}, None, {"worker": 1}),
        (None, {"scheduler": 2}, {"scheduler": 2}),
        ({"worker": 1}, {"scheduler": 2}, {"worker": 1, "scheduler": 2}),
    )

    for worker_data, scheduler_data, expected_data in test_cases:
        scheduler = create_scheduler()
        worker_stats = (
            GenericKVConnectorStats(data=worker_data) if worker_data else None
        )
        scheduler_stats = (
            GenericKVConnectorStats(data=scheduler_data) if scheduler_data else None
        )
        scheduler.connector = Mock()
        scheduler.connector.get_kv_connector_stats.return_value = (
            scheduler_stats if worker_stats is None else None
        )
        scheduler.connector.take_events.return_value = []

        def update_connector_output(
            kv_connector_output: KVConnectorOutput,
            scheduler=scheduler,
            scheduler_stats=scheduler_stats,
        ):
            scheduler.connector.get_kv_connector_stats.return_value = scheduler_stats

        scheduler.connector.update_connector_output.side_effect = (
            update_connector_output
        )

        model_output = ModelRunnerOutput(
            req_ids=["req_0"],
            sampled_token_ids=[[123]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[None],
            kv_connector_output=KVConnectorOutput(kv_connector_stats=worker_stats)
            if worker_stats
            else None,
        )
        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=None,
            num_scheduled_tokens={"req_0": 1},
            total_num_scheduled_tokens=1,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
        )

        engine_core_outputs = scheduler.update_from_output(
            scheduler_output, model_output
        )

        final_scheduler_stats = next(iter(engine_core_outputs.values())).scheduler_stats
        assert final_scheduler_stats is not None
        final_stats = final_scheduler_stats.kv_connector_stats
        assert final_stats == expected_data


def test_scheduler_ec_connector_stats():
    """Test worker-side, scheduler-side, and combined EC connector stats."""

    class GenericECConnectorStats(ECConnectorStats):
        def reset(self):
            self.data = {}

        def aggregate(self, other: ECConnectorStats) -> ECConnectorStats:
            self.data.update(other.data)
            return self

        def reduce(self) -> dict[str, int | float]:
            return {}

        def is_empty(self) -> bool:
            return not self.data

    test_cases = (
        ({"worker": 1}, None, {"worker": 1}),
        (None, {"scheduler": 2}, {"scheduler": 2}),
        ({"worker": 1}, {"scheduler": 2}, {"worker": 1, "scheduler": 2}),
    )

    for worker_data, scheduler_data, expected_data in test_cases:
        scheduler = create_scheduler()
        worker_stats = (
            GenericECConnectorStats(data=worker_data) if worker_data else None
        )
        scheduler_stats = (
            GenericECConnectorStats(data=scheduler_data) if scheduler_data else None
        )
        scheduler.ec_connector = Mock()
        scheduler.ec_connector.take_unavailable_requests.return_value = set()
        scheduler.ec_connector.take_events.return_value = ()
        scheduler.ec_connector.get_ec_connector_stats.return_value = (
            scheduler_stats if worker_stats is None else None
        )

        def update_connector_output(
            ec_connector_output: ECConnectorOutput,
            scheduler=scheduler,
            scheduler_stats=scheduler_stats,
        ):
            scheduler.ec_connector.get_ec_connector_stats.return_value = scheduler_stats

        scheduler.ec_connector.update_connector_output.side_effect = (
            update_connector_output
        )

        model_output = ModelRunnerOutput(
            req_ids=["req_0"],
            sampled_token_ids=[[123]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[None],
            ec_connector_output=ECConnectorOutput(ec_connector_stats=worker_stats)
            if worker_stats
            else None,
        )
        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=None,
            num_scheduled_tokens={"req_0": 1},
            total_num_scheduled_tokens=1,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
        )

        engine_core_outputs = scheduler.update_from_output(
            scheduler_output, model_output
        )

        final_scheduler_stats = next(iter(engine_core_outputs.values())).scheduler_stats
        assert final_scheduler_stats is not None
        final_stats = final_scheduler_stats.ec_connector_stats
        assert final_stats == expected_data


def test_ec_connector_update_connector_output_called():
    """Test that worker-side EC connector output is forwarded to the
    EC connector's update_connector_output hook."""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        use_ec_connector=True,
        ec_role="ec_consumer",
    )
    assert scheduler.ec_connector is not None
    scheduler.ec_connector.update_connector_output = (  # type: ignore[method-assign]
        Mock()
    )

    scheduler_output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        scheduled_encoder_inputs={},
        scheduled_spec_decode_tokens={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )
    ec_connector_output = ECConnectorOutput(finished_sending={"hash_test1"})
    model_runner_output = ModelRunnerOutput(
        req_ids=[],
        ec_connector_output=ec_connector_output,
    )

    scheduler.update_from_output(scheduler_output, model_runner_output)

    scheduler.ec_connector.update_connector_output.assert_called_once_with(
        ec_connector_output
    )


# ==============================================================================
# Variable-length encoder cross-attention block allocation tests
# ==============================================================================


def _create_encoder_decoder_scheduler(
    block_size: int = 16,
    num_blocks: int = 10000,
    max_num_batched_tokens: int = 8192,
    max_num_seqs: int = 16,
) -> Scheduler:
    """Create a scheduler configured for encoder-decoder cross-attention
    block allocation testing.

    Constructs a scheduler with both FullAttentionManager (self-attention) and
    CrossAttentionManager (cross-attention) KV cache groups, then patches it
    to behave as an encoder-decoder model.
    """
    from vllm.v1.core.encoder_cache_manager import EncoderDecoderCacheManager

    model_config = ModelConfig(model="facebook/opt-125m", dtype="float16", seed=42)
    # Without chunked prefill the config rejects a context longer than the step.
    model_config.max_model_len = min(model_config.max_model_len, max_num_batched_tokens)
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_num_batched_tokens,
        # is_encoder_decoder disables chunked prefill and prefix caching
        is_encoder_decoder=True,
    )
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=False,
    )
    cache_config.num_gpu_blocks = num_blocks

    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
    )

    # KV cache config with both self-attention and cross-attention groups,
    # mirroring an encoder-decoder model like Whisper.
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["self_attn_layer"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["cross_attn_layer"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
                CrossAttentionManager.config(),
            ),
        ],
    )

    # Construct the scheduler. Since opt-125m is not truly encoder-decoder,
    # the __init__ won't set up encoder-decoder internals. We patch them
    # after construction.
    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=block_size,
        hash_block_size=block_size,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )

    # Patch to enable encoder-decoder behavior in the scheduling loop.
    scheduler.is_encoder_decoder = True
    scheduler.max_num_encoder_input_tokens = max_num_batched_tokens
    scheduler.encoder_cache_manager = EncoderDecoderCacheManager(
        cache_size=max_num_batched_tokens
    )

    return scheduler


def _get_num_cross_attn_blocks(scheduler: Scheduler, request_id: str) -> int:
    """Get the number of cross-attention blocks allocated for a request."""
    manager = scheduler.kv_cache_manager
    for i, group in enumerate(manager.kv_cache_config.kv_cache_groups):
        if issubclass(group.manager_cls, CrossAttentionManager):
            return len(manager.get_block_ids(request_id)[i])
    raise AssertionError("No cross-attention group found")


def test_variable_length_cross_attn_block_allocation():
    """Test that cross-attention blocks are allocated per-request based on
    actual encoder input length, not a fixed maximum.

    Fixed max-encoder-length allocation would assign
    `ceil(max_encoder_tokens / block_size)` blocks to
    every request whereas with dynamic allocation, exactly
    `ceil(actual_encoder_tokens / block_size)` blocks are assigned
    to each request.
    """
    block_size = 16
    scheduler = _create_encoder_decoder_scheduler(block_size=block_size)

    # Create requests with distinctly different encoder input lengths,
    # simulating variable-length audio inputs to a model like Whisper.
    encoder_lengths = [500, 1000, 200]
    num_prompt_tokens = 100  # Decoder prompt tokens

    requests = []
    for i, enc_len in enumerate(encoder_lengths):
        req = create_requests(
            num_requests=1,
            num_tokens=num_prompt_tokens,
            mm_hashes_list=[[f"enc_hash_{i}"]],
            mm_positions=[[PlaceholderRange(offset=0, length=enc_len)]],
            req_ids=[f"req_{i}"],
        )[0]
        requests.append(req)

    # Add and schedule all requests.
    for req in requests:
        scheduler.add_request(req)

    output = scheduler.schedule()

    # All requests should be scheduled.
    assert len(output.scheduled_new_reqs) == len(requests)

    # Verify cross-attention blocks per request match the actual encoder length.
    from math import ceil

    for req, enc_len in zip(requests, encoder_lengths):
        expected_blocks = ceil(enc_len / block_size)
        actual_blocks = _get_num_cross_attn_blocks(scheduler, req.request_id)

        assert actual_blocks == expected_blocks, (
            f"Request {req.request_id} with {enc_len} encoder tokens: "
            f"expected {expected_blocks} cross-attn blocks, "
            f"got {actual_blocks}"
        )

    # Verify that different encoder lengths produce different block counts,
    # confirming variable-length (not fixed-max) allocation.
    block_counts = [
        _get_num_cross_attn_blocks(scheduler, req.request_id) for req in requests
    ]
    assert len(set(block_counts)) > 1, (
        "All requests have the same number of cross-attn blocks, "
        "suggesting static max-based allocation instead of per-request"
    )


def test_cross_attn_blocks_not_over_allocated():
    """Test that cross-attention blocks are not over-allocated compared to
    what each request actually needs."""
    from math import ceil

    block_size = 16
    max_encoder_tokens = 1500  # e.g., Whisper's max mel-spectrogram length
    scheduler = _create_encoder_decoder_scheduler(block_size=block_size)

    # Request with a small encoder input (much less than the max).
    small_enc_len = 200
    request = create_requests(
        num_requests=1,
        num_tokens=100,
        mm_hashes_list=[["enc_small"]],
        mm_positions=[[PlaceholderRange(offset=0, length=small_enc_len)]],
        req_ids=["req_small"],
    )[0]

    scheduler.add_request(request)
    output = scheduler.schedule()

    assert len(output.scheduled_new_reqs) == 1

    actual_blocks = _get_num_cross_attn_blocks(scheduler, request.request_id)
    expected_blocks = ceil(small_enc_len / block_size)
    max_blocks = ceil(max_encoder_tokens / block_size)

    # Blocks should match the actual encoder length.
    assert actual_blocks == expected_blocks, (
        f"Expected {expected_blocks} blocks for {small_enc_len} encoder tokens, "
        f"got {actual_blocks}"
    )

    # Blocks should be strictly less than what max-based allocation would give.
    assert actual_blocks < max_blocks, (
        f"Cross-attn blocks ({actual_blocks}) should be less than max "
        f"({max_blocks}), indicating no over-allocation"
    )


def test_cross_attn_blocks_not_under_allocated():
    """Test that cross-attention blocks are sufficient for each request's
    actual encoder input length. Every encoder token must have a slot.

    Tests various edge cases including exact block boundaries, off-by-one,
    and the minimum/maximum encoder input sizes.
    """
    from math import ceil

    block_size = 16

    # Test various encoder lengths including edge cases around block boundaries.
    test_cases = [
        1,  # Minimum: single encoder token
        block_size - 1,  # Just under one full block
        block_size,  # Exactly one full block
        block_size + 1,  # Just over one block (needs 2 blocks)
        block_size * 10,  # Exact multiple of block size
        block_size * 10 + 1,  # One over exact multiple
        1500,  # Whisper's typical max
    ]

    for enc_len in test_cases:
        scheduler = _create_encoder_decoder_scheduler(block_size=block_size)

        request = create_requests(
            num_requests=1,
            num_tokens=100,
            mm_hashes_list=[[f"enc_{enc_len}"]],
            mm_positions=[[PlaceholderRange(offset=0, length=enc_len)]],
            req_ids=[f"req_{enc_len}"],
        )[0]

        scheduler.add_request(request)
        output = scheduler.schedule()

        assert len(output.scheduled_new_reqs) == 1

        actual_blocks = _get_num_cross_attn_blocks(scheduler, request.request_id)
        expected_blocks = ceil(enc_len / block_size)

        # Number of blocks must be exactly ceil(enc_len / block_size).
        assert actual_blocks == expected_blocks, (
            f"Encoder length {enc_len}: expected {expected_blocks} blocks, "
            f"got {actual_blocks}"
        )

        # Total available slots must be >= encoder tokens (no under-allocation).
        total_slots = actual_blocks * block_size
        assert total_slots >= enc_len, (
            f"Encoder length {enc_len}: total slots {total_slots} < "
            f"needed {enc_len} (under-allocation)"
        )


def test_cross_attn_zero_blocks_without_encoder_inputs():
    """Test that requests without encoder inputs get zero cross-attention
    blocks, even when the scheduler is configured for encoder-decoder."""
    block_size = 16
    scheduler = _create_encoder_decoder_scheduler(block_size=block_size)

    # Create a text-only request (no mm_features).
    request = create_requests(
        num_requests=1,
        num_tokens=100,
        req_ids=["req_text_only"],
    )[0]

    # Text-only request has no encoder inputs.
    assert not request.has_encoder_inputs

    scheduler.add_request(request)
    output = scheduler.schedule()

    assert len(output.scheduled_new_reqs) == 1

    # No cross-attention blocks should be allocated.
    actual_blocks = _get_num_cross_attn_blocks(scheduler, request.request_id)
    assert actual_blocks == 0, (
        f"Text-only request should have 0 cross-attn blocks, got {actual_blocks}"
    )


def test_eagle3_mm_encoder_cache_with_shift():
    """Test EAGLE3 encoder scheduling accounts for shift_computed_tokens.

    Regression test for issue #32469: When EAGLE3 is enabled with
    disable_chunked_mm_input=True, ensure encoder inputs are scheduled
    when tokens overlap the MM range, properly accounting for
    shift_computed_tokens in the boundary calculation.

    Without the fix, the scheduler would fail to schedule encoder inputs
    at the boundary, causing "Encoder cache miss" errors.
    """
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=1024,
        disable_chunked_mm_input=True,
        max_model_len=2048,
        num_speculative_tokens=4,  # This enables EAGLE with shift=1
    )

    mm_start_pos = 100
    mm_length = 576

    mm_positions = [
        [PlaceholderRange(offset=mm_start_pos, length=mm_length)],
    ]

    requests = create_requests(
        num_requests=1,
        num_tokens=mm_start_pos + mm_length + 100,
        mm_positions=mm_positions,
    )

    # Start with some tokens already computed to simulate decoding
    request = requests[0]
    request.num_computed_tokens = 0

    scheduler.add_request(request)
    output = scheduler.schedule()

    assert output is not None
    shift_computed_tokens = 1
    req_id = request.request_id

    assert req_id in output.num_scheduled_tokens
    num_scheduled = output.num_scheduled_tokens[req_id]

    mm_feature = request.mm_features[0]
    start_pos = mm_feature.mm_position.offset
    tokens_end = request.num_computed_tokens + num_scheduled
    scheduled_end_with_shift = tokens_end + shift_computed_tokens

    # Assert that we scheduled into the MM range (test setup verification)
    assert scheduled_end_with_shift > start_pos, (
        f"Test setup error: expected to schedule into MM range. "
        f"scheduled_end_with_shift={scheduled_end_with_shift}, "
        f"start_pos={start_pos}"
    )

    # The key assertion: when scheduled tokens overlap MM range
    # (accounting for EAGLE's shift), encoder MUST be scheduled.
    # Without the fix, this would fail at the boundary case.
    assert req_id in output.scheduled_encoder_inputs, (
        f"Encoder input missing: scheduled {num_scheduled} tokens "
        f"(computed={request.num_computed_tokens}, end={tokens_end}, "
        f"shifted_end={scheduled_end_with_shift}) overlapping MM at "
        f"{start_pos}. The fix must schedule encoder inputs."
    )


def test_free_encoder_inputs_respects_unconfirmed_placeholders():
    """Regression test for issue #38551 (rollback path): under async
    scheduling with speculative decoding, num_computed_tokens is advanced
    optimistically and can be rolled back when in-flight draft tokens are
    rejected. Freeing an encoder input as soon as num_computed_tokens passes
    the end of its placeholder range allows a later rollback to rewind back
    into the range, after which the worker's MM-embedding gather reads an
    evicted entry and crashes the engine with "Encoder cache miss". The
    scheduler must retain the input until the *confirmed* progress
    (num_computed_tokens - num_output_placeholders) passes the range end, so
    that no pending rejection can rewind into the range."""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        num_speculative_tokens=3,
    )
    mm_start_pos = 50
    mm_length = 100
    mm_positions = [
        [PlaceholderRange(offset=mm_start_pos, length=mm_length)],
    ]
    request = create_requests(
        num_requests=1,
        num_tokens=mm_start_pos + mm_length + 100,
        mm_positions=mm_positions,
    )[0]
    manager = scheduler.encoder_cache_manager
    manager.allocate(request, 0)
    mm_end = mm_start_pos + mm_length

    # One optimistically-scheduled in-flight step advanced num_computed_tokens
    # by 1 sampled + 3 draft tokens; none are confirmed yet, so all 4 are
    # still output placeholders that a rejection could rewind.
    request.num_output_placeholders = 4

    # Optimistic progress reaches the end of the MM range, but the confirmed
    # position (mm_end + 1 - 4) is still inside it: a rejection could rewind
    # back into the range, so the entry must be retained.
    request.num_computed_tokens = mm_end + 1
    scheduler._free_encoder_inputs(request)
    assert manager.get_cached_input_ids(request) == {0}

    # Confirmed position still inside the range.
    request.num_computed_tokens = mm_end + 3
    scheduler._free_encoder_inputs(request)
    assert manager.get_cached_input_ids(request) == {0}

    # Confirmed position (mm_end + 4 - 4) now reaches the range end: even if
    # every unconfirmed token is rejected, progress cannot rewind into the
    # range, so the entry is freed.
    request.num_computed_tokens = mm_end + 4
    scheduler._free_encoder_inputs(request)
    assert manager.get_cached_input_ids(request) == set()


def test_free_encoder_inputs_notifies_the_ec_connector():
    """The connector learns the item is consumed, not just that the request ended.

    Connectors hold per-item transfer state (remote buffers, reservations);
    waiting for `request_finished` pins it for the whole generation.
    """
    scheduler = create_scheduler(model="llava-hf/llava-1.5-7b-hf")
    mm_start_pos, mm_length = 50, 100
    request = create_requests(
        num_requests=1,
        num_tokens=mm_start_pos + mm_length + 10,
        mm_positions=[[PlaceholderRange(offset=mm_start_pos, length=mm_length)]],
    )[0]
    scheduler.encoder_cache_manager.allocate(request, 0)
    scheduler.ec_connector = Mock()

    request.num_computed_tokens = mm_start_pos + mm_length - 1
    scheduler._free_encoder_inputs(request)
    scheduler.ec_connector.update_state_after_free.assert_not_called()

    request.num_computed_tokens = mm_start_pos + mm_length
    scheduler._free_encoder_inputs(request)
    scheduler.ec_connector.update_state_after_free.assert_called_once_with(request, 0)


def test_unavailable_encoder_input_fails_the_request_as_retryable():
    """An encoder input the connector gave up on must end the request.

    `FinishReason.ERROR` is the retryable channel the KV connector already uses
    for load failures, so the caller can re-issue; deferring instead parked the
    request until the client timed out.
    """
    scheduler = create_scheduler(model="llava-hf/llava-1.5-7b-hf")
    request = create_requests(
        num_requests=1,
        num_tokens=160,
        mm_positions=[[PlaceholderRange(offset=50, length=100)]],
    )[0]
    scheduler.add_request(request)
    scheduler.ec_connector = Mock()
    scheduler.ec_connector.take_unavailable_requests.return_value = {request.request_id}
    # `request_finished` reports (delay_free, params) for the request teardown.
    scheduler.ec_connector.request_finished.return_value = (False, None)
    scheduler.ec_connector.take_events.return_value = ()
    scheduler.ec_connector.take_evictable_items.return_value = ()

    scheduler_output = scheduler.schedule()
    outputs = scheduler.update_from_output(
        scheduler_output,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )

    assert request.status == RequestStatus.FINISHED_ERROR
    engine_outputs = outputs[0].outputs
    assert [o.finish_reason for o in engine_outputs] == [FinishReason.ERROR]


def _create_mm_request_with_embedding_positions(
    request_id: str, identifier: str, is_embed: list[bool]
) -> Request:
    return create_requests(
        num_requests=1,
        num_tokens=len(is_embed),
        mm_hashes_list=[[identifier]],
        mm_positions=[
            [
                PlaceholderRange(
                    offset=0,
                    length=len(is_embed),
                    is_embed=torch.tensor(is_embed),
                )
            ]
        ],
        req_ids=[request_id],
    )[0]


def test_encoder_cache_accepts_matching_embed_count():
    """An actively referenced entry is reused when embedding counts match."""
    scheduler = create_scheduler(model="llava-hf/llava-1.5-7b-hf")
    identifier = "reused-client-uuid"
    owner = _create_mm_request_with_embedding_positions(
        "owner", identifier, [True, True, True, False, False, False]
    )
    compatible = _create_mm_request_with_embedding_positions(
        "compatible", identifier, [True, False, True, False, True, False, False]
    )
    scheduler.encoder_cache_manager.allocate(owner, 0)
    scheduler.add_request(compatible)

    scheduler_output = scheduler.schedule()

    assert compatible.request_id in scheduler_output.num_scheduled_tokens
    assert compatible.request_id not in scheduler.encoder_cache_mismatch_reqs
    assert compatible.request_id not in scheduler_output.scheduled_encoder_inputs


def test_encoder_cache_rejects_mismatched_embed_count(caplog_vllm):
    """A completed request's freeable entry rejects an incompatible reuse."""
    scheduler = create_scheduler(model="llava-hf/llava-1.5-7b-hf")
    identifier = "reused-client-uuid"
    owner = _create_mm_request_with_embedding_positions(
        "owner", identifier, [True, True, True, False, False, False]
    )
    mismatched = _create_mm_request_with_embedding_positions(
        "mismatched", identifier, [True, True, True, True, False, False]
    )
    scheduler.encoder_cache_manager.allocate(owner, 0)
    scheduler.encoder_cache_manager.free(owner)
    freeable_slots_before = scheduler.encoder_cache_manager.num_freeable_slots
    scheduler.add_request(mismatched)

    scheduler_output = scheduler.schedule()
    assert not scheduler_output.num_scheduled_tokens
    assert mismatched.request_id in scheduler.encoder_cache_mismatch_reqs
    assert (
        "multimodal identifier 'reused-client-uuid' holds 3 embeddings"
        in caplog_vllm.text
        and "expects 4" in caplog_vllm.text
    )

    outputs = scheduler.update_from_output(
        scheduler_output,
        ModelRunnerOutput(req_ids=[]),
    )

    assert mismatched.status == RequestStatus.FINISHED_ERROR
    assert not scheduler.encoder_cache_mismatch_reqs
    assert mismatched.request_id not in scheduler.requests
    assert scheduler.encoder_cache_manager.cached[identifier] == set()
    assert (
        mismatched.request_id not in scheduler.encoder_cache_manager.request_cached_ids
    )
    assert scheduler.encoder_cache_manager.freeable[identifier] == 3
    assert scheduler.encoder_cache_manager.num_freeable_slots == freeable_slots_before
    output = outputs[mismatched.client_index].outputs[0]
    assert output.request_id == mismatched.request_id
    assert output.finish_reason == FinishReason.ERROR

    healthy = create_requests(num_requests=1, req_ids=["healthy"], num_tokens=6)[0]
    scheduler.add_request(healthy)
    next_output = scheduler.schedule()
    assert healthy.request_id in next_output.num_scheduled_tokens


def test_encoder_cache_embed_count_mismatch_restores_prior_hit_state():
    """A prior hit is released when a later mismatch fails the request."""
    scheduler = create_scheduler(model="llava-hf/llava-1.5-7b-hf")
    manager = scheduler.encoder_cache_manager
    valid_identifier = "valid-reuse"
    mismatch_identifier = "mismatched-reuse"
    valid_owner = _create_mm_request_with_embedding_positions(
        "valid-owner", valid_identifier, [True, True, False]
    )
    mismatch_owner = _create_mm_request_with_embedding_positions(
        "mismatch-owner", mismatch_identifier, [True, True, True, False]
    )
    manager.allocate(valid_owner, 0)
    manager.free(valid_owner)
    manager.allocate(mismatch_owner, 0)
    manager.free(mismatch_owner)
    freeable_slots_before = manager.num_freeable_slots

    request = create_requests(
        num_requests=1,
        num_tokens=7,
        mm_hashes_list=[[valid_identifier, mismatch_identifier]],
        mm_positions=[
            [
                PlaceholderRange(
                    offset=0,
                    length=3,
                    is_embed=torch.tensor([True, True, False]),
                ),
                PlaceholderRange(
                    offset=3,
                    length=4,
                    is_embed=torch.tensor([True, True, True, True]),
                ),
            ]
        ],
        req_ids=["partially-mutated"],
    )[0]
    scheduler.add_request(request)

    scheduler_output = scheduler.schedule()
    assert not scheduler_output.num_scheduled_tokens
    assert request.request_id in scheduler.encoder_cache_mismatch_reqs
    assert request.request_id in manager.cached[valid_identifier]
    assert valid_identifier not in manager.freeable
    assert manager.num_freeable_slots == freeable_slots_before - 2

    outputs = scheduler.update_from_output(
        scheduler_output,
        ModelRunnerOutput(req_ids=[]),
    )

    assert request.status == RequestStatus.FINISHED_ERROR
    assert request.request_id not in scheduler.requests
    assert request.request_id not in manager.request_cached_ids
    assert manager.cached[valid_identifier] == set()
    assert manager.freeable[valid_identifier] == 2
    assert manager.freeable[mismatch_identifier] == 3
    assert manager.num_freeable_slots == freeable_slots_before
    output = outputs[request.client_index].outputs[0]
    assert output.finish_reason == FinishReason.ERROR


def test_encoder_cache_rejects_mismatched_embed_count_within_request():
    """One request cannot reuse an identifier with a different embed count."""
    scheduler = create_scheduler(model="llava-hf/llava-1.5-7b-hf")
    identifier = "reused-within-request"
    request = create_requests(
        num_requests=1,
        num_tokens=8,
        mm_hashes_list=[[identifier, identifier]],
        mm_positions=[
            [
                PlaceholderRange(
                    offset=0,
                    length=4,
                    is_embed=torch.tensor([True, True, False, False]),
                ),
                PlaceholderRange(
                    offset=4,
                    length=4,
                    is_embed=torch.tensor([True, True, True, False]),
                ),
            ]
        ],
        req_ids=["mismatched-within-request"],
    )[0]
    scheduler.add_request(request)

    scheduler_output = scheduler.schedule()
    assert not scheduler_output.num_scheduled_tokens
    assert request.request_id in scheduler.encoder_cache_mismatch_reqs
    assert identifier not in scheduler.encoder_cache_manager.cached

    outputs = scheduler.update_from_output(
        scheduler_output,
        ModelRunnerOutput(req_ids=[]),
    )

    assert request.status == RequestStatus.FINISHED_ERROR
    assert not scheduler.encoder_cache_mismatch_reqs
    assert request.request_id not in scheduler.requests
    output = outputs[request.client_index].outputs[0]
    assert output.request_id == request.request_id
    assert output.finish_reason == FinishReason.ERROR


@pytest.mark.parametrize("prefill_lookahead", [1, 3])
def test_drafter_lookahead_encoder_cache_cap_makes_progress(prefill_lookahead):
    """Regression test for #40707: with a drafter look-ahead, two adjacent
    images that only fit in the encoder cache one at a time must not deadlock.
    Stopping short of the second image by the look-ahead used to leave the
    first image unfreed, so the second could never be allocated."""
    image_len = 600
    scheduler = create_scheduler(max_num_batched_tokens=900, max_model_len=2048)
    scheduler.num_prefill_lookahead = prefill_lookahead
    scheduler.max_num_encoder_input_tokens = 900
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=900)

    num_tokens = 2 * image_len + 20
    request = create_requests(
        num_requests=1,
        num_tokens=num_tokens,
        mm_positions=[
            [
                PlaceholderRange(offset=10, length=image_len),
                PlaceholderRange(offset=10 + image_len, length=image_len),
            ]
        ],
        max_tokens=1,
        req_ids=["req"],
    )[0]
    scheduler.add_request(request)

    scheduled_inputs = []
    while request.num_computed_tokens < num_tokens:
        output = scheduler.schedule()
        assert output.num_scheduled_tokens.get("req", 0) > 0
        scheduled_inputs += output.scheduled_encoder_inputs.get("req", [])
        scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=["req"],
                sampled_token_ids=[[]],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )
    assert scheduled_inputs == [0, 1]


@pytest.mark.parametrize("prefill_lookahead", [1, 3])
@pytest.mark.parametrize("past_chunk_end", [0, 1, 2])
def test_drafter_lookahead_encoder_cache_cap_respects_token_budget(
    prefill_lookahead, past_chunk_end
):
    """An unallocatable input reached only by look-ahead must not grow the chunk."""
    budget = 100
    scheduler = create_scheduler(max_num_batched_tokens=budget, max_model_len=2048)
    scheduler.num_prefill_lookahead = prefill_lookahead
    scheduler.max_num_encoder_input_tokens = 1000
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=300)

    request = create_requests(
        num_requests=1,
        num_tokens=budget + past_chunk_end + 320,
        mm_positions=[
            [
                PlaceholderRange(offset=10, length=80),
                PlaceholderRange(offset=budget + past_chunk_end, length=300),
            ]
        ],
        max_tokens=1,
        req_ids=["req"],
    )[0]
    scheduler.add_request(request)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens["req"] == budget
    assert output.scheduled_encoder_inputs["req"] == [0]


def test_free_encoder_inputs_unchanged_without_spec_decode():
    """Without speculative decoding, encoder inputs are freed as soon as
    num_computed_tokens passes the placeholder range, as before."""
    scheduler = create_scheduler(model="llava-hf/llava-1.5-7b-hf")
    mm_positions = [[PlaceholderRange(offset=50, length=100)]]
    request = create_requests(
        num_requests=1,
        num_tokens=250,
        mm_positions=mm_positions,
    )[0]
    manager = scheduler.encoder_cache_manager
    manager.allocate(request, 0)

    request.num_computed_tokens = 149
    scheduler._free_encoder_inputs(request)
    assert manager.get_cached_input_ids(request) == {0}

    request.num_computed_tokens = 150
    scheduler._free_encoder_inputs(request)
    assert manager.get_cached_input_ids(request) == set()


def test_waiting_encoder_stall_does_not_starve_later_requests():
    """A waiting request stalled by the encoder cache must not end the pass.

    Regression test: the zero-token branch used to `break`, letting the first
    encoder-stalled request starve every request queued behind it.
    """
    scheduler = create_scheduler(model="llava-hf/llava-1.5-7b-hf")
    scheduler.max_num_encoder_input_tokens = 0
    stalled, ready = create_requests(
        num_requests=2,
        num_tokens=100,
        mm_positions=[[PlaceholderRange(offset=0, length=50)], []],
        req_ids=["stalled", "ready"],
    )
    scheduler.add_request(stalled)
    scheduler.add_request(ready)

    output = scheduler.schedule()

    assert "ready" in output.num_scheduled_tokens


def test_waiting_encoder_stall_is_counted_as_deferred():
    """The requeue must go through skip_request's deferred_waiting accounting.

    A hand-rolled pop-and-prepend left the request out of `deferred_waiting`,
    skewing the DP prefill-capacity signal.
    """
    scheduler = create_scheduler(model="llava-hf/llava-1.5-7b-hf")
    scheduler.max_num_encoder_input_tokens = 0
    stalled = create_requests(
        num_requests=1,
        num_tokens=100,
        mm_positions=[[PlaceholderRange(offset=0, length=50)]],
        req_ids=["stalled"],
    )[0]
    scheduler.add_request(stalled)

    scheduler.schedule()

    assert stalled in scheduler.deferred_waiting


def test_waiting_encoder_stall_kv_holder_keeps_drain_priority():
    """A stalled request holding KV blocks must stay on the drain-first queue.

    Async KV-load resumes hold blocks and are drained before plain waiting
    requests; a hand-rolled requeue sent them to the plain queue.
    """
    scheduler = create_scheduler(model="llava-hf/llava-1.5-7b-hf")
    scheduler.max_num_encoder_input_tokens = 0
    stalled = create_requests(
        num_requests=1,
        num_tokens=100,
        mm_positions=[[PlaceholderRange(offset=0, length=50)]],
        req_ids=["stalled"],
    )[0]
    stalled.num_computed_tokens = 10
    scheduler.add_request(stalled)

    scheduler.schedule()

    assert stalled in scheduler.kv_holding_waiting


@pytest.mark.parametrize(
    "kv_exhausted", [False, True], ids=["lookahead", "kv-exhausted"]
)
def test_running_skip_releases_only_new_encoder_cache_hits(kv_exhausted):
    """Skipping a running request preserves the prior chunk's encoder reference."""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=600,
        long_prefill_token_threshold=1,
        max_model_len=2048,
        encoder_cache_size=576,
        block_size=1 if kv_exhausted else 16,
        num_blocks=2 if kv_exhausted else 10000,
    )
    scheduler.num_prefill_lookahead = 1 if kv_exhausted else 3
    if kv_exhausted:
        scheduler.scheduler_reserve_full_isl = False
        scheduler.defer_block_free = True
    manager = scheduler.encoder_cache_manager
    owner, successor = create_requests(
        2,
        num_tokens=578,
        mm_hashes_list=[["owner_image", "next_image"], ["successor_image"]],
        mm_positions=[
            [PlaceholderRange(0, 574), PlaceholderRange(574, 1)],
            [PlaceholderRange(0, 574)],
        ],
        req_ids=["owner", "successor"],
    )
    manager.allocate(owner, 0)

    running = create_requests(
        1,
        num_tokens=4,
        mm_hashes_list=[["prior_image", "next_image"]],
        mm_positions=[[PlaceholderRange(0, 2), PlaceholderRange(2, 1)]],
        req_ids=["running"],
    )[0]
    scheduler.add_request(running)
    scheduler.add_request(successor)
    assert scheduler.schedule().num_scheduled_tokens == {"running": 1}
    assert manager.get_cached_input_ids(running) == {0}

    # Make the second image a hit before the running request's next step.
    manager.free(owner)
    assert manager.can_allocate(owner, 1, 576, 0)
    manager.allocate(owner, 1)
    manager.free(owner)
    output = scheduler.schedule()

    assert running.status == RequestStatus.RUNNING
    assert manager.get_cached_input_ids(running) == {0}
    if kv_exhausted:
        assert not output.num_scheduled_tokens
        assert "next_image" in manager.freeable
    else:
        assert output.num_scheduled_tokens == {"successor": 1}
        assert "next_image" in output.free_encoder_mm_hashes


def test_waiting_skip_releases_encoder_cache_hits_on_lookahead_zero():
    """Skipping a waiting request after an encoder hit must release its pin.

    When `_try_schedule_encoder_inputs` pulls a cached item out of `freeable`
    and `_reserve_prefill_lookahead` then shrinks `num_new_tokens` to 0, the
    requeued waiting request must not hold the encoder cache entry pinned and
    starve later requests from evicting it.
    """
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_seqs=4,
        max_num_batched_tokens=600,
        max_model_len=2048,
        encoder_cache_size=576,
    )
    scheduler.num_prefill_lookahead = 3
    manager = scheduler.encoder_cache_manager

    seed = create_requests(
        num_requests=1,
        num_tokens=576,
        mm_hashes_list=[["img_cached"]],
        mm_positions=[[PlaceholderRange(offset=0, length=576)]],
        req_ids=["seed"],
    )[0]
    manager.allocate(seed, 0)
    manager.free(seed)
    assert "img_cached" in manager.freeable
    assert manager.num_freeable_slots == 576

    # Advance `filler` into RUNNING so step 2 consumes 599 of 600 batched tokens,
    # leaving token_budget=1 before the WAITING queue runs.
    filler = create_requests(
        num_requests=1, num_tokens=1199, max_tokens=1, req_ids=["filler"]
    )[0]
    scheduler.add_request(filler)
    step1 = scheduler.schedule()
    assert step1.num_scheduled_tokens == {"filler": 600}

    # `blocked` has 3 remaining prompt tokens (`num_computed_tokens=575` of 578)
    # and `num_prefill_lookahead=3`: _try_schedule_encoder_inputs hits `img_cached`
    # first and _reserve_prefill_lookahead then shrinks num_new_tokens to 0.
    blocked = create_requests(
        num_requests=1,
        num_tokens=578,
        mm_hashes_list=[["img_cached"]],
        mm_positions=[[PlaceholderRange(offset=0, length=576)]],
        max_tokens=1,
        req_ids=["blocked"],
    )[0]
    blocked.num_computed_tokens = 575
    successor = create_requests(
        num_requests=1,
        num_tokens=10,
        mm_hashes_list=[["img_new"]],
        mm_positions=[[PlaceholderRange(offset=0, length=1)]],
        max_tokens=1,
        req_ids=["successor"],
    )[0]

    scheduler.add_request(blocked)
    scheduler.add_request(successor)

    output = scheduler.schedule()

    assert "blocked" not in output.num_scheduled_tokens
    assert "blocked" not in manager.request_cached_ids
    assert "successor" in output.num_scheduled_tokens
    assert output.scheduled_encoder_inputs["successor"] == [0]
    assert "img_cached" not in manager.cached


def test_waiting_skip_releases_encoder_cache_hit_on_unchunked_mm_zero():
    """Multi-item unchunked rollback to 0 must release earlier cache hits."""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_seqs=4,
        max_num_batched_tokens=600,
        max_model_len=2048,
        disable_chunked_mm_input=True,
        encoder_cache_size=576,
    )
    scheduler.num_prefill_lookahead = 1
    manager = scheduler.encoder_cache_manager

    seed = create_requests(
        num_requests=1,
        num_tokens=561,
        mm_hashes_list=[["img_0"]],
        mm_positions=[[PlaceholderRange(offset=1, length=560)]],
        req_ids=["seed"],
    )[0]
    manager.allocate(seed, 0)
    manager.free(seed)
    assert "img_0" in manager.freeable
    assert manager.num_freeable_slots == 576

    # Advance `filler` into RUNNING so step 2 consumes 595 of 600 batched tokens,
    # leaving token_budget=5 before the WAITING queue runs.
    filler = create_requests(
        num_requests=1, num_tokens=1195, max_tokens=1, req_ids=["filler"]
    )[0]
    scheduler.add_request(filler)
    step1 = scheduler.schedule()
    assert step1.num_scheduled_tokens == {"filler": 600}

    # Prompt has img_0 [1, 561) (cached) followed by img_1 [561, 1121) (uncached).
    # Resuming from num_computed_tokens=560 with budget=5 reaches img_0, hits
    # check_and_update_cache, and then rolls num_new_tokens back to
    # max(0, 561 - (560 + 1)) = 0 on img_1.
    req = create_requests(
        num_requests=1,
        num_tokens=1150,
        mm_hashes_list=[["img_0", "img_1"]],
        mm_positions=[
            [
                PlaceholderRange(offset=1, length=560),
                PlaceholderRange(offset=561, length=560),
            ]
        ],
        max_tokens=1,
        req_ids=["req"],
    )[0]
    req.num_computed_tokens = 560

    scheduler.add_request(req)

    output = scheduler.schedule()

    assert "req" not in output.num_scheduled_tokens
    assert "req" not in manager.request_cached_ids
    assert "img_0" in manager.freeable
    assert manager.num_freeable_slots == 576


@pytest.mark.parametrize("zero_token_path", ["lookahead", "unchunked_mm"])
def test_waiting_skip_preserves_shared_encoder_cache_owner(zero_token_path: str):
    """Zero-token skip releases only the skipped request's ref, not another owner's."""
    is_lookahead = zero_token_path == "lookahead"
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_seqs=4,
        max_num_batched_tokens=600,
        max_model_len=2048,
        disable_chunked_mm_input=not is_lookahead,
        encoder_cache_size=576,
    )
    scheduler.num_prefill_lookahead = 3 if is_lookahead else 1
    manager = scheduler.encoder_cache_manager

    mm_hash = "img_cached" if is_lookahead else "img_0"
    owner = create_requests(
        num_requests=1,
        num_tokens=576 if is_lookahead else 577,
        mm_hashes_list=[[mm_hash]],
        mm_positions=[
            [PlaceholderRange(offset=0, length=576)]
            if is_lookahead
            else [PlaceholderRange(offset=1, length=576)]
        ],
        req_ids=["owner"],
    )[0]
    manager.allocate(owner, 0)
    assert manager.cached[mm_hash] == {"owner"}
    assert mm_hash not in manager.freeable
    assert manager.num_freeable_slots == 0

    # Consume 599 (lookahead) or 595 (unchunked_mm) of 600 batched tokens in
    # step 2 so the waiting queue sees token_budget=1 or 5.
    filler = create_requests(
        num_requests=1,
        num_tokens=1199 if is_lookahead else 1195,
        max_tokens=1,
        req_ids=["filler"],
    )[0]
    scheduler.add_request(filler)
    step1 = scheduler.schedule()
    assert step1.num_scheduled_tokens == {"filler": 600}

    if is_lookahead:
        blocked = create_requests(
            num_requests=1,
            num_tokens=578,
            mm_hashes_list=[[mm_hash]],
            mm_positions=[[PlaceholderRange(offset=0, length=576)]],
            max_tokens=1,
            req_ids=["blocked"],
        )[0]
        blocked.num_computed_tokens = 575
    else:
        blocked = create_requests(
            num_requests=1,
            num_tokens=1160,
            mm_hashes_list=[[mm_hash, "img_1"]],
            mm_positions=[
                [
                    PlaceholderRange(offset=1, length=576),
                    PlaceholderRange(offset=577, length=560),
                ]
            ],
            max_tokens=1,
            req_ids=["blocked"],
        )[0]
        blocked.num_computed_tokens = 576

    successor = create_requests(
        num_requests=1,
        num_tokens=10,
        mm_hashes_list=[["img_new"]],
        mm_positions=[[PlaceholderRange(offset=0, length=1)]],
        max_tokens=1,
        req_ids=["successor"],
    )[0]
    scheduler.add_request(blocked)
    scheduler.add_request(successor)

    output = scheduler.schedule()

    # The skipped request drops its pin, while `owner` keeps the entry live and
    # blocks eviction by `successor`.
    assert "blocked" not in output.num_scheduled_tokens
    assert "blocked" not in manager.request_cached_ids
    assert manager.cached[mm_hash] == {"owner"}
    assert mm_hash not in manager.freeable
    assert manager.num_freeable_slots == 0
    assert "successor" not in output.num_scheduled_tokens

    # Once `owner` releases, all 576 slots become reclaimable immediately.
    manager.free(owner)
    assert manager.cached[mm_hash] == set()
    assert mm_hash in manager.freeable
    assert manager.num_freeable_slots == 576


def test_encoder_cache_retained_across_preemption_and_resume():
    """Regression guard for issue #38551 (preemption path).

    A request preempted under KV pressure resets num_computed_tokens to 0
    and drops its encoder references (scheduler._preempt_request calls
    encoder_cache_manager.free). Because that only moves the entry into
    `freeable` (it is not evicted), the worker still holds it: the scheduler
    must NOT report the mm_hash as freed. On resume, re-requesting the
    encoder input must pull the still-cached entry back out of `freeable`
    without scheduling a recompute, keeping the scheduler and worker
    consistent. The spec-rollback retention margin does not gate this path,
    so it is covered separately here."""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        num_speculative_tokens=3,
    )
    mm_positions = [[PlaceholderRange(offset=50, length=100)]]
    request = create_requests(
        num_requests=1,
        num_tokens=250,
        mm_hashes_list=[["img_a"]],
        mm_positions=mm_positions,
    )[0]
    manager = scheduler.encoder_cache_manager
    mm_hash = request.mm_features[0].identifier

    # Prefill scheduled and computed the encoder input; it is pinned.
    manager.allocate(request, 0)
    assert manager.get_cached_input_ids(request) == {0}

    # Preemption drops the request's encoder references (scheduler.py:
    # _preempt_request -> encoder_cache_manager.free) and resets progress.
    manager.free(request)
    request.num_computed_tokens = 0
    # The entry is now ref-free but only `freeable` (not evicted): the
    # worker still holds it, so nothing must be reported as freed.
    assert mm_hash in manager.cached
    assert mm_hash in manager.freeable
    assert manager.get_freed_mm_hashes() == []

    # Resume re-requests the encoder output. The still-cached entry is pulled
    # back out of `freeable` with no recompute and no worker-side free.
    assert manager.check_and_update_cache(request, 0) is True
    assert mm_hash not in manager.freeable
    assert manager.get_cached_input_ids(request) == {0}
    assert manager.get_freed_mm_hashes() == []


def test_encoder_cache_recomputed_when_evicted_during_preemption():
    """Companion to the retention case (issue #38551, preemption path).

    If a preempted request's retained encoder entry IS evicted under memory
    pressure before it resumes, the scheduler reports the mm_hash as freed
    (so the worker drops it) and a resume must schedule a recompute rather
    than assume the worker still holds it. check_and_update_cache must
    return False so the encoder input is re-scheduled."""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        num_speculative_tokens=3,
    )
    mm_positions = [[PlaceholderRange(offset=50, length=100)]]
    request = create_requests(
        num_requests=1,
        num_tokens=250,
        mm_hashes_list=[["img_a"]],
        mm_positions=mm_positions,
    )[0]
    manager = scheduler.encoder_cache_manager
    mm_hash = request.mm_features[0].identifier

    manager.allocate(request, 0)
    # Preemption drops references; the entry becomes freeable.
    manager.free(request)
    request.num_computed_tokens = 0
    assert mm_hash in manager.freeable

    # A new request with a different image hits memory pressure and evicts
    # the freeable entry to make room.
    other = create_requests(
        num_requests=1,
        num_tokens=250,
        mm_hashes_list=[["img_b"]],
        mm_positions=mm_positions,
        req_ids=["1"],
    )[0]
    manager.num_free_slots = 50  # force eviction of the freeable entry
    assert manager.can_allocate(
        other, 0, encoder_compute_budget=10_000, num_embeds_to_schedule=0
    )

    # The evicted entry is reported to the worker, which drops it.
    assert mm_hash not in manager.cached
    assert manager.get_freed_mm_hashes() == [mm_hash]

    # On resume the original request must recompute (cache miss is correct).
    assert manager.check_and_update_cache(request, 0) is False


@pytest.mark.parametrize("use_kv_connector", [False, True])
def test_ec_connector_ensure_cache_available_defers_request(use_kv_connector):
    """Test that ensure_cache_available() returning False defers the request.

    When the EC connector signals a prefetch is in progress (returns False),
    the scheduler should:
    1. Not schedule the request (no KV cache or encoder cache allocated)
    2. Still schedule other requests behind the deferred one
    3. Schedule the deferred request on the next step when ensure_cache_available
       returns True and has_cache_item returns True
    """
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        enable_prefix_caching=True,
        use_kv_connector=use_kv_connector,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )
    assert scheduler.ec_connector is not None

    NUM_TOKENS = 200
    NUM_ENCODER_TOKENS = 100

    request_deferred = create_requests(
        num_requests=1,
        num_tokens=NUM_TOKENS,
        mm_positions=[[PlaceholderRange(offset=0, length=NUM_ENCODER_TOKENS)]],
        req_ids=["deferred"],
    )[0]

    request_behind = create_requests(
        num_requests=1,
        num_tokens=20,
        req_ids=["behind"],
    )[0]

    # --- Step 1: ensure_cache_available returns False → request deferred ---
    scheduler.ec_connector.ensure_cache_available = Mock(  # type: ignore[method-assign]
        return_value=False
    )

    scheduler.add_request(request_deferred)
    scheduler.add_request(request_behind)
    output = scheduler.schedule()

    # ensure_cache_available must have been called with (request, num_computed_tokens=0)
    # for a brand-new request that has no cached tokens yet.
    ensure_call = scheduler.ec_connector.ensure_cache_available.call_args
    assert ensure_call.args == (request_deferred, 0)
    # Deferred request must NOT be scheduled
    assert request_deferred.request_id not in output.num_scheduled_tokens
    _assert_right_encoder_cache_allocated(scheduler, expected_total_allocated=0)
    # No KV blocks allocated for the deferred request
    assert not any(
        scheduler.kv_cache_manager.get_block_ids(request_deferred.request_id)
    )

    # The text-only request behind the deferred one MUST still be scheduled
    assert request_behind.request_id in output.num_scheduled_tokens
    assert output.num_scheduled_tokens[request_behind.request_id] == 20

    # --- Step 2: prefetch done, cache exists → request scheduled ---
    # has_cache_item is called inside _try_schedule_encoder_inputs (not during
    # deferral), so it is only relevant here in step 2.
    scheduler.ec_connector.ensure_cache_available = Mock(  # type: ignore[method-assign]
        return_value=True
    )
    scheduler.ec_connector.has_cache_item = Mock(  # type: ignore[method-assign]
        return_value=True
    )

    output = scheduler.schedule()

    # Now the deferred request should be scheduled
    assert request_deferred.request_id in output.num_scheduled_tokens
    assert output.num_scheduled_tokens[request_deferred.request_id] == NUM_TOKENS
    _assert_right_encoder_cache_allocated(scheduler, requests=[request_deferred])
    # EC connector metadata should carry the deferred request's MM data
    _assert_right_ec_connector_metadata(
        output, mm_features_list=request_deferred.mm_features
    )
    # No local encoder compute — all loaded externally
    _assert_right_encoder_inputs(output, expected_total_reqs=0)


@pytest.mark.parametrize("running", [False, True])
def test_ec_connector_does_not_pin_future_runner_hits_at_admission(running):
    """Future hits remain evictable so they cannot block earlier inputs."""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=32,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=128,
        mm_positions=[[PlaceholderRange(offset=80, length=32)]],
    )
    scheduler.add_request(request)
    if running:
        output = scheduler.schedule()
        assert output.num_scheduled_tokens[request.request_id] == 32

    manager = scheduler.encoder_cache_manager
    manager.allocate(request, 0)
    manager.free(request)
    request.mm_features[0].data = None
    mm_hash = request.mm_features[0].identifier

    output = scheduler.schedule()
    assert output.num_scheduled_tokens[request.request_id] == 32
    assert not output.scheduled_encoder_inputs
    assert request.request_id not in manager.cached[mm_hash]


@pytest.mark.parametrize("connector_name", ["ECExampleConnector", "ECTieringConnector"])
def test_ec_connector_schedules_evicted_local_runner_hit(connector_name, tmp_path):
    """A local input can be re-encoded when its runner hit is evicted."""
    ec_config = ECTransferConfig(
        ec_connector=connector_name,
        ec_role="ec_both",
        ec_connector_extra_config={
            "ec_cpu_bytes": 1 << 20,
            "shared_storage_path": str(tmp_path),
        },
    )
    ec_config.mm_encoder_output_widths = {"image": 4096}
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=64,
        use_ec_connector=ec_config,
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=128,
        mm_hashes_list=[["new-image", "cached-image"]],
        mm_positions=[
            [
                PlaceholderRange(offset=0, length=32),
                PlaceholderRange(offset=32, length=32),
            ]
        ],
    )
    (other,) = create_requests(
        num_requests=1,
        mm_hashes_list=[["other-image"]],
        mm_positions=[[PlaceholderRange(offset=0, length=32)]],
        req_ids=["other"],
    )
    manager = EncoderCacheManager(cache_size=64)
    scheduler.encoder_cache_manager = manager
    connector = scheduler.get_ec_connector()
    assert connector is not None
    connector.bind_encoder_cache_query(manager.get_cached_num_encoder_embeds)
    manager.allocate(request, 1)
    manager.free(request)
    manager.allocate(other, 0)
    manager.free(other)
    request.ec_transfer_params = {"new-image": {}}
    scheduler.add_request(request)

    try:
        output = scheduler.schedule()
        assert output.num_scheduled_tokens[request.request_id] == 64
        assert output.scheduled_encoder_inputs[request.request_id] == [0, 1]
    finally:
        scheduler.shutdown()


def test_prefill_schedules_placeholder_tokens_without_encoder_embeddings():
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=48,
    )
    scheduler.max_num_encoder_input_tokens = 0
    (request,) = create_requests(
        num_requests=1,
        num_tokens=128,
        mm_positions=[
            [
                PlaceholderRange(
                    offset=32,
                    length=32,
                    is_embed=torch.tensor([False] * 16 + [True] * 16),
                ),
            ]
        ],
    )
    scheduler.add_request(request)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens[request.request_id] == 48
    assert not output.scheduled_encoder_inputs


@pytest.mark.parametrize(
    "replay_tokens,window_loaded,local_hit",
    [(128, False, True), (128, False, False), (0, False, False), (128, True, False)],
)
def test_ec_connector_waits_for_embeddings_in_prefix_replay(
    replay_tokens, window_loaded, local_hit
):
    """A replayed image must finish loading before its request is admitted."""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        enable_prefix_caching=True,
        use_kv_connector=None if local_hit else mock_kv(640, is_async=False),
        use_ec_connector=True,
        ec_role="ec_consumer",
    )
    scheduler.prefix_replay_tokens = replay_tokens
    scheduler.prefix_replay_group_ids = (0,)
    if not local_hit:
        connector = scheduler.connector
        assert connector is not None
        connector.get_loaded_kv_cache_group_ids = Mock(  # type: ignore[method-assign]
            return_value=(0,) if window_loaded else ()
        )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=819,
        mm_positions=[[PlaceholderRange(offset=383, length=184)]],
    )
    if local_hit:
        (seed,) = create_requests(
            num_requests=1,
            num_tokens=819,
            mm_positions=[[PlaceholderRange(offset=383, length=184)]],
            req_ids=["seed"],
        )
        scheduler.kv_cache_manager.allocate_slots(seed, 640)
        scheduler.kv_cache_manager.cache_blocks(seed, 640)
        scheduler.kv_cache_manager.free(seed)
    loaded = set()

    def ensure_cache_available(request, num_computed_tokens):
        return all(
            feature.mm_position.offset + feature.mm_position.length
            <= num_computed_tokens
            or feature.identifier in loaded
            for feature in request.mm_features
        )

    assert scheduler.ec_connector is not None
    scheduler.ec_connector.ensure_cache_available = (  # type: ignore[method-assign]
        ensure_cache_available
    )
    scheduler.ec_connector.has_cache_item = Mock(  # type: ignore[method-assign]
        return_value=True
    )
    scheduler.add_request(request)
    output = scheduler.schedule()

    if replay_tokens and not window_loaded:
        assert request.request_id not in output.num_scheduled_tokens
        assert not scheduler.encoder_cache_manager.cached
        loaded.add(request.mm_features[0].identifier)
        output = scheduler.schedule()

    (admitted,) = output.scheduled_new_reqs
    expected_start = 640 - (0 if window_loaded else replay_tokens)
    assert admitted.num_computed_tokens == expected_start
    assert output.num_scheduled_tokens[request.request_id] == 819 - expected_start
    assert not output.scheduled_encoder_inputs
    if replay_tokens and not window_loaded:
        _assert_right_ec_connector_metadata(output, request.mm_features)


def test_ec_connector_defers_running_request_for_async_reload():
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=32,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )
    request = create_requests(
        num_requests=1,
        num_tokens=128,
        mm_positions=[[PlaceholderRange(offset=48, length=32)]],
        req_ids=["request"],
    )[0]
    assert scheduler.ec_connector is not None
    scheduler.ec_connector.ensure_cache_available = Mock(  # type: ignore[method-assign]
        side_effect=[True, False]
    )

    scheduler.add_request(request)
    first_output = scheduler.schedule()
    assert first_output.num_scheduled_tokens[request.request_id] == 32

    second_output = scheduler.schedule()
    assert request.request_id not in second_output.num_scheduled_tokens
    ensure_call = scheduler.ec_connector.ensure_cache_available.call_args
    assert ensure_call.args[:2] == (request, 32)


def test_ec_connector_pending_prefetch_only_checks_future_mm_features():
    """Test that future mm feature filtering only yields features beyond
    the computed token frontier.

    Features already within num_computed_tokens (past/boundary) must be
    filtered out; only features that extend beyond the frontier (future) should
    be yielded so that connector implementations know which items to prefetch.

    Filter cases:
      "past":     end = 0  + 16 = 16 <  32 → filtered OUT
      "boundary": end = 16 + 16 = 32 == 32 → filtered OUT (condition is >, not >=)
      "future":   end = 48 + 32 = 80 >  32 → yielded
    """
    BLOCK_SIZE = 16
    NUM_COMPUTED_TOKENS = BLOCK_SIZE * 2  # 32
    NUM_TOKENS = BLOCK_SIZE * 8  # 128

    HASH_PAST = "hash_past"
    HASH_BOUNDARY = "hash_boundary"
    HASH_FUTURE = "hash_future"

    request = create_requests(
        num_requests=1,
        num_tokens=NUM_TOKENS,
        mm_hashes_list=[[HASH_PAST, HASH_BOUNDARY, HASH_FUTURE]],
        mm_positions=[
            [
                PlaceholderRange(offset=0, length=BLOCK_SIZE),  # end=16 (past)
                PlaceholderRange(offset=16, length=BLOCK_SIZE),  # end=32 (boundary)
                PlaceholderRange(offset=48, length=BLOCK_SIZE * 2),  # end=80 (future)
            ]
        ],
        block_size=BLOCK_SIZE,
    )[0]

    future_hashes = [
        f.identifier
        for f in request.mm_features
        if f.mm_position.offset + f.mm_position.length > NUM_COMPUTED_TOKENS
    ]

    assert future_hashes == [HASH_FUTURE], (
        f"Expected only {HASH_FUTURE!r} from future mm feature filtering, "
        f"got {future_hashes!r}. Past/boundary features must be filtered out."
    )


def test_async_load_reservation_prevents_wedge_e2e():
    """Same wedge scenario as PR #40968's lateral-preemption e2e test, but
    resolved by reservation-based admission control instead of preemption.

    A (8 blocks) and B (5 blocks) both want an async KV load, sharing a 4-block
    prefix, in a 10-block pool (9 usable). Admitting both loads would wedge:
    once their recvs finish neither can complete its local prefill (8+5 > 9).

    Here the reservation gate refuses to admit B's load while A's full sequence
    is still reserved, so B never holds blocks and A is free to complete - no
    deadlock, and (unlike lateral preemption) B is never preempted.
    """
    BLOCK_SIZE = 16
    A_TOKENS = BLOCK_SIZE * 8  # bigger request
    B_TOKENS = BLOCK_SIZE * 5  # smaller request
    MATCHED_TOKENS = BLOCK_SIZE * 4  # 4-block prefix loaded for both
    NUM_BLOCKS = 10  # 9 usable; both prefixes fit, but not both full sequences

    scheduler = create_scheduler(
        block_size=BLOCK_SIZE,
        num_blocks=NUM_BLOCKS,
        max_num_seqs=4,
        max_num_batched_tokens=A_TOKENS * 2,
        use_kv_connector=mock_kv(matched_tokens=MATCHED_TOKENS, is_async=True),
    )

    [a] = create_requests(
        num_requests=1, num_tokens=A_TOKENS, block_size=BLOCK_SIZE, req_ids=["a"]
    )
    [b] = create_requests(
        num_requests=1, num_tokens=B_TOKENS, block_size=BLOCK_SIZE, req_ids=["b"]
    )
    scheduler.add_request(a)
    scheduler.add_request(b)

    EMPTY_OUTPUT = ModelRunnerOutput(
        req_ids=[],
        sampled_token_ids=[],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )

    # Step 1: A's load is admitted; B's is held back by the reservation (B never
    # holds blocks, so the wedge precondition - both holding prefixes - is gone).
    out1 = scheduler.schedule()
    assert a.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert a.num_computed_tokens == MATCHED_TOKENS
    assert b.status == RequestStatus.WAITING
    assert not any(scheduler.kv_cache_manager.get_block_ids(b.request_id))
    assert len(scheduler.running) == 0
    scheduler.update_from_output(out1, EMPTY_OUTPUT)

    # Step 2: nothing changes until A's recv lands.
    out2 = scheduler.schedule()
    assert len(scheduler.running) == 0
    a_finished = dataclasses.replace(
        EMPTY_OUTPUT,
        kv_connector_output=KVConnectorOutput(finished_recving=[a.request_id]),
    )
    scheduler.update_from_output(out2, a_finished)

    # Step 3: A makes forward progress straight to RUNNING - no preemption was
    # needed because B never wedged it.
    out3 = scheduler.schedule()
    assert a.status == RequestStatus.RUNNING
    assert a in scheduler.running
    assert a.request_id in {req.req_id for req in out3.scheduled_new_reqs}
    assert b.status == RequestStatus.WAITING
    assert b.num_preemptions == 0
    assert not any(scheduler.kv_cache_manager.get_block_ids(b.request_id))


def test_async_load_admission_reads_parked_reservations_from_cache(monkeypatch):
    """Admitting an async KV load computes only its own reservation, not that of
    every load already parked, which made admissions quadratic in a burst."""
    scheduler = create_scheduler(
        max_num_seqs=128, use_kv_connector=mock_kv(matched_tokens=64, is_async=True)
    )
    for request in create_requests(num_requests=64, num_tokens=80):
        scheduler.add_request(request)
    scheduler.update_from_output(scheduler.schedule(), EMPTY_MODEL_RUNNER_OUTPUT)

    remaining = Mock(wraps=scheduler._request_remaining_blocks)
    monkeypatch.setattr(scheduler, "_request_remaining_blocks", remaining)
    new_ids = [f"new{i}" for i in range(8)]
    for request in create_requests(num_requests=8, num_tokens=80, req_ids=new_ids):
        scheduler.add_request(request)
    scheduler.schedule()

    assert [call.args[0].request_id for call in remaining.call_args_list] == new_ids
    parked = scheduler._parked_reservations
    assert scheduler._parked_reserved_blocks == sum(map(remaining, parked)) > 0


def test_failed_load_reservation_keeps_new_async_loads_out():
    """Promotion frees a failed load's blocks, but it still needs its full sequence.
    A stale reservation would admit a new load into them and overcommit the pool."""
    from tests.v1.kv_connector.unit.utils import create_model_runner_output

    scheduler = create_scheduler(
        num_blocks=16, use_kv_connector=mock_kv(matched_tokens=96, is_async=True)
    )
    scheduler.recompute_kv_load_failures = True
    failed, new = create_requests(2, num_tokens=160, req_ids=["failed", "new"])
    scheduler.add_request(failed)
    output = scheduler.schedule()
    ids = {failed.request_id}
    scheduler.update_from_output(
        output, create_model_runner_output([], finished_recving=ids, failed_recving=ids)
    )

    # Failed loads ignore external hits. Keep the promoted request waiting
    # for in-flight output while the scheduler considers the new async load.
    assert scheduler.connector is not None
    failed.num_stale_output_tokens = 1
    scheduler.schedule()
    assert failed.status == RequestStatus.WAITING
    assert failed.skip_reading_external_kv
    assert (
        scheduler._parked_reserved_blocks == failed.num_tokens // scheduler.block_size
    )
    scheduler.add_request(new)
    scheduler.schedule()
    assert new.status == RequestStatus.WAITING

    failed.num_stale_output_tokens = 0
    output = scheduler.schedule()
    assert output.num_scheduled_tokens[failed.request_id] == failed.num_tokens
    assert failed.status == RequestStatus.RUNNING


def _run_async_load_events(spec, num_spec_tokens, seed, on_demand):
    """Random receives, failed loads, invalid blocks and aborts on a tight pool.
    Returns every step's decisions and the events that occurred."""
    from tests.v1.kv_connector.unit.utils import create_model_runner_output

    rng = random.Random(seed)
    s = create_scheduler(
        num_blocks=64,
        use_kv_connector=mock_kv(matched_tokens=0, is_async=True),
        kv_cache_layer_config=spec,
        num_speculative_tokens=num_spec_tokens,
        enable_logging_iteration_details=True,
    )
    s.recompute_kv_load_failures = True
    if on_demand:
        s._reserve_parked = s._inflight_prefills.add  # type: ignore[method-assign]
        s._unreserve_parked = lambda _: None  # type: ignore[method-assign]

    def match(request, computed):
        if rng.random() < 0.1:
            return None, False
        tokens = min(rng.randrange(12), (request.num_tokens - computed) // 16) * 16
        return (tokens, True) if tokens else (0, False)

    def check_reservations():
        parked = s._parked_reservations
        assert parked == {r: s._request_remaining_blocks(r) for r in parked}
        assert s._parked_reserved_blocks == sum(parked.values())
        if any(r.status != RequestStatus.WAITING_FOR_REMOTE_KVS for r in parked):
            events.add("promoted_load_held")
        # The queues' tally follows every transition too.
        assert dataclasses.astuple(_queued_workload(s)) == pytest.approx(
            dataclasses.astuple(_scan_queued_workload(s))
        )

    assert s.connector is not None
    s.connector.get_num_new_matched_tokens = match  # type: ignore[method-assign]
    decisions, events = [], set()
    for step in range(60):
        for i in range(rng.choice((0, 1, 2, 6))):
            tokens, max_tokens = rng.randrange(16, 400), rng.randrange(1, 8)
            ids = [f"{step}.{i}"]
            s.add_request(
                create_requests(
                    1, tokens, max_tokens=max_tokens, req_ids=ids, ignore_eos=True
                )[0]
            )
        output = s.schedule()
        check_reservations()
        requests = sorted(s.requests.items())
        states = [(k, r.status, r.num_computed_tokens) for k, r in requests]
        decisions.append((sorted(output.num_scheduled_tokens.items()), states))
        finished: set[str] = set()
        failed: set[str] = set()
        invalid: set[int] = set()
        for req_id, r in requests:
            if (
                r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                and req_id not in s.finished_recving_kv_req_ids
            ):
                x = rng.random()
                blocks = s.kv_cache_manager.get_block_ids(req_id)[0]
                if x < 0.4:
                    (failed if x < 0.15 else finished).add(req_id)
                elif x < 0.5 and blocks and blocks[0] != 0:
                    invalid.add(blocks[0])
        events |= {"received"} if finished else set()
        events |= {"failed"} if failed else set()
        events |= {"invalid_blocks"} if invalid else set()
        s.update_from_output(
            output,
            create_model_runner_output(
                [s.requests[i] for i in sorted(output.num_scheduled_tokens)],
                finished_recving=finished | failed,
                failed_recving=failed,
                invalid_block_ids=invalid,
            ),
        )
        check_reservations()
        for req_id in sorted(s.requests):
            if rng.random() < 0.02:
                s.finish_requests(req_id, RequestStatus.FINISHED_ABORTED)
                events.add("aborted")
        check_reservations()
    return decisions, events


@pytest.mark.parametrize(
    "spec,num_spec_tokens",
    [
        (None, None),
        (None, 2),
        (new_sliding_window_layer(sliding_window=64), None),
    ],
    ids=["full", "full_spec_decode", "sliding_window"],
)
def test_cached_reservations_admit_like_on_demand_sum(spec, num_spec_tokens):
    """Caching must not change admission through any async load transition, including
    a scheduled load's leftover draft blocks, which count until the step ends."""
    seen = set()
    for seed in range(8):
        decisions, events = _run_async_load_events(spec, num_spec_tokens, seed, False)
        assert decisions == _run_async_load_events(spec, num_spec_tokens, seed, True)[0]
        seen |= events
    assert seen == {
        "received",
        "failed",
        "invalid_blocks",
        "aborted",
        "promoted_load_held",
    }


def _create_hybrid_mamba_connector_scheduler(
    matched_tokens: int,
    block_size: int = 16,
    num_blocks: int = 100,
    supports_divergent_hits: bool = True,
    hash_block_size: int | None = None,
) -> Scheduler:
    """FA + Mamba ("align" cache mode) scheduler with a MockKVConnector."""
    model_config = ModelConfig(
        model="facebook/opt-125m", dtype="float16", seed=42, skip_tokenizer_init=True
    )
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=8192,
            max_model_len=8192,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            watermark=0.0,
        ),
        model_config=model_config,
        cache_config=CacheConfig(
            block_size=block_size,
            enable_prefix_caching=True,
            prefix_match_unit=hash_block_size,
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MockKVConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "matched_tokens": matched_tokens,
                "is_async": False,
                "supports_divergent_local_hybrid_hits": supports_divergent_hits,
            },
        ),
    )
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["fa"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=block_size,
                    shapes=((1, 1),),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
    )
    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=block_size,
        hash_block_size=hash_block_size or block_size,
        collect_stats=True,
    )


def _seed_hybrid_prefix(
    manager: KVCacheManager, num_blocks: int, block_size: int
) -> tuple[list[int], list[int]]:
    """Prefill a prefix one block per step so that align-mode Mamba caches
    the state at every block boundary. Returns the FA and Mamba block ids."""
    [fill] = create_requests(
        num_requests=1,
        num_tokens=num_blocks * block_size,
        max_tokens=1,
        same_prompt=True,
        block_size=block_size,
        req_ids=["fill"],
    )
    computed_blocks, num_computed, _ = manager.get_computed_blocks(fill)
    assert num_computed == 0
    mamba_ids = []
    for i in range(num_blocks):
        manager.allocate_slots(
            fill, block_size, new_computed_blocks=computed_blocks if i == 0 else None
        )
        fill.num_computed_tokens += block_size
        fa_ids, group_mamba_ids = manager.get_block_ids(fill.request_id)
        mamba_ids.append(group_mamba_ids[i])
    manager.free(fill)
    return fa_ids, mamba_ids


@pytest.mark.parametrize("matched_tokens", [0, 64])
def test_external_hit_rejected_by_replay_preserves_local_mamba_state(matched_tokens):
    scheduler = _create_hybrid_mamba_connector_scheduler(
        matched_tokens, block_size=64, hash_block_size=16, supports_divergent_hits=False
    )
    manager = scheduler.kv_cache_manager
    scheduler.aux_output_connector = InlineAuxOutputSchedulerConnector(manager, 128)

    [seed] = create_requests(num_requests=1, num_tokens=150, same_prompt=True)
    for end in (144, 150):
        assert manager.allocate_slots(seed, end - seed.num_computed_tokens) is not None
        seed.num_computed_tokens = end
    manager.free(seed)

    [reader] = create_requests(num_requests=1, num_tokens=230, same_prompt=True)
    assert reader.sampling_params is not None
    reader.sampling_params.routed_experts_prompt_start = 144
    scheduler.add_request(reader)
    [scheduled] = scheduler.schedule().scheduled_new_reqs

    # The local tail has a checkpoint at 144. A host offer from 128 through
    # 192 needs routing rows beyond 144 and cannot replace that checkpoint.
    assert scheduled.num_computed_tokens == 144
    assert (
        scheduled.block_ids[1][(144 - 1) // 64]
        != manager.block_pool.null_block.block_id
    )


@pytest.mark.parametrize(
    "matched_tokens,expected_num_computed",
    [
        # No external hit: resume on the deepest locally-consistent boundary
        # (block 0's state survives for both groups).
        (0, 16),
        # One external block on top of the reconciled local boundary.
        (16, 32),
    ],
)
def test_hybrid_per_group_hit_divergence_with_connector(
    matched_tokens: int, expected_num_computed: int
):
    """Per-group prefix hits can diverge for hybrid models with a connector
    (#46453): under block pressure the FA prefix tail is evicted while a
    deeper Mamba state block survives. The scheduler must not report the
    deeper hit as locally computed (evicted FA blocks are not resident ->
    engine crash / dirty KV); it falls back to the reconciled boundary that
    every group is consistent at.
    """
    block_size = 16
    scheduler = _create_hybrid_mamba_connector_scheduler(matched_tokens)
    manager = scheduler.kv_cache_manager

    # Seed a 4-block prefix so both groups cache all four boundaries.
    fa_ids, mamba_ids = _seed_hybrid_prefix(manager, 4, block_size)

    # Evict the FA tail and the middle mamba states; block 0 (both groups)
    # and the deep mamba state at block 3 survive.
    manager.evict_blocks({fa_ids[2], fa_ids[3], mamba_ids[1], mamba_ids[2]})

    # A replay of the prefix plus one extra block now sees diverged
    # per-group hits: FA stops at the evicted tail, while the mamba lookup
    # finds the deeper surviving state.
    [replay] = create_requests(
        num_requests=1,
        num_tokens=5 * block_size,
        max_tokens=1,
        same_prompt=True,
        block_size=block_size,
        req_ids=["replay"],
    )
    per_group_hits = manager.get_num_cached_tokens_per_group(replay)
    assert per_group_hits == (2 * block_size, 4 * block_size)  # diverged

    scheduler.add_request(replay)
    output = scheduler.schedule()
    [new_req] = output.scheduled_new_reqs
    assert new_req.num_computed_tokens == expected_num_computed


@pytest.mark.parametrize(
    "max_cache_hit,expected_num_computed", [(95, 80), (0, 0)], ids=["kept", "capped"]
)
def test_hybrid_divergent_hit_fallback_is_capped_at_retained_auxiliary_outputs(
    max_cache_hit, expected_num_computed
):
    block_size = 16
    scheduler = _create_hybrid_mamba_connector_scheduler(16)
    manager = scheduler.kv_cache_manager
    _, mamba_ids = _seed_hybrid_prefix(manager, 4, block_size)
    manager.evict_blocks({mamba_ids[1], mamba_ids[2], mamba_ids[3]})
    connector = _aux_output_connector(scheduler)
    connector.max_cache_hit = Mock(  # type: ignore[method-assign]
        return_value=max_cache_hit
    )
    scheduler.aux_output_connector = connector
    [replay] = create_requests(
        num_requests=1,
        num_tokens=6 * block_size,
        max_tokens=1,
        same_prompt=True,
        block_size=block_size,
        req_ids=["replay"],
    )
    scheduler.add_request(replay)

    [new_req] = scheduler.schedule().scheduled_new_reqs

    assert new_req.num_computed_tokens == expected_num_computed


@pytest.mark.parametrize(
    (
        "supports_divergent_local_hybrid_hits",
        "matched_tokens",
        "replay_blocks",
        "expected_num_computed",
    ),
    [
        (True, 0, 5, 16),
        (True, 16, 6, 80),
        (False, 16, 6, 32),
    ],
)
def test_hybrid_fa_deeper_hit_respects_connector_lookup_policy(
    supports_divergent_local_hybrid_hits: bool,
    matched_tokens: int,
    replay_blocks: int,
    expected_num_computed: int,
):
    """A capable connector may restore missing Mamba state at the deeper FA
    boundary. An external miss or an incapable connector uses a locally
    consistent boundary instead.
    """
    block_size = 16
    scheduler = _create_hybrid_mamba_connector_scheduler(
        matched_tokens,
        supports_divergent_hits=supports_divergent_local_hybrid_hits,
    )
    manager = scheduler.kv_cache_manager

    # Seed a 4-block prefix in both groups.
    _, mamba_ids = _seed_hybrid_prefix(manager, 4, block_size)

    # Keep all FA blocks; evict every mamba state but block 0. FA reaches 4
    # blocks, the mamba hit only reaches 1 -> diverged (FA > Mamba).
    manager.evict_blocks({mamba_ids[1], mamba_ids[2], mamba_ids[3]})

    [replay] = create_requests(
        num_requests=1,
        num_tokens=replay_blocks * block_size,
        max_tokens=1,
        same_prompt=True,
        block_size=block_size,
        req_ids=["replay"],
    )
    per_group_hits = manager.get_num_cached_tokens_per_group(replay)
    assert per_group_hits == (4 * block_size, 1 * block_size)  # FA deeper

    scheduler.add_request(replay)
    output = scheduler.schedule()
    [new_req] = output.scheduled_new_reqs
    assert new_req.num_computed_tokens == expected_num_computed


def _make_encoder_instance_request(scheduler, text_prefix=8, image_tokens=16):
    """One request whose image sits after some text, as an EPD proxy sends it.

    `create_scheduler` builds a text-only model, so `compute_mm_encoder_budget`
    leaves the encoder cache at zero capacity; give it room so the admitted path
    is reachable.
    """
    ecm = scheduler.encoder_cache_manager
    ecm.cache_size = ecm.num_free_slots = ecm.num_freeable_slots = 8 * image_tokens
    scheduler.max_num_encoder_input_tokens = 8 * image_tokens

    (request,) = create_requests(
        num_requests=1,
        num_tokens=text_prefix + image_tokens + 4,
        # Completion must hinge on the prompt being encoded, not on max_tokens.
        max_tokens=16,
        mm_hashes_list=[["img-hash-0"]],
        mm_positions=[[PlaceholderRange(offset=text_prefix, length=image_tokens)]],
    )
    scheduler.add_request(request)
    return request


def _make_eccpu_scheduler(ec_role, cpu_blocks, **scheduler_kwargs):
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        use_ec_connector=True,
        ec_role=ec_role,
        **scheduler_kwargs,
    )
    config = scheduler.vllm_config
    ec_config = config.ec_transfer_config
    assert ec_config is not None
    dtype = config.model_config.dtype
    assert isinstance(dtype, torch.dtype)
    width = config.model_config.get_inputs_embeds_size()
    ec_config.ec_connector = "ECCPUConnector"
    ec_config.mm_encoder_output_widths = {"image": width}
    ec_config.ec_connector_extra_config = {
        "ec_cpu_bytes": cpu_blocks * width * dtype.itemsize,
    }
    connector = ECCPUConnector(config, ECConnectorRole.SCHEDULER)
    scheduler.ec_connector = connector
    connector.bind_encoder_cache_query(
        scheduler.encoder_cache_manager.get_cached_num_encoder_embeds
    )
    return scheduler, connector


@pytest.mark.usefixtures("dist_init")
@pytest.mark.parametrize("reset", [False, True])
def test_ec_cpu_pending_save_defers_encoder_input(
    reset: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A GPU miss can reuse a pending CPU save unless the cache is reset."""
    scheduler, connector = _make_eccpu_scheduler("ec_both", cpu_blocks=1)
    (request,) = create_requests(
        num_requests=1,
        num_tokens=8,
        mm_hashes_list=[["image"]],
        mm_positions=[[PlaceholderRange(offset=4, length=1)]],
    )
    try:
        # A previous step dispatched a save. No GPU copy remains.
        connector.update_state_after_alloc(request, 0)
        save_step = SchedulerOutput.make_empty()
        save = connector.build_connector_meta(save_step)
        save_step.ec_connector_metadata = save
        assert "image" in save.saves

        scheduler.add_request(request)
        prefix = scheduler.schedule()
        assert prefix.num_scheduled_tokens == {request.request_id: 4}
        assert not prefix.scheduled_encoder_inputs
        assert isinstance(prefix.ec_connector_metadata, ECCPUConnectorMetadata)
        assert not prefix.ec_connector_metadata.loads
        idle = scheduler.schedule()
        assert idle.total_num_scheduled_tokens == 0

        if reset:
            connector.reset()
        else:
            assert isinstance(idle.ec_connector_metadata, ECCPUConnectorMetadata)
            config = scheduler.vllm_config
            ensure_ec_transfer_initialized(config)
            try:
                worker_connector = get_ec_transfer()
                assert isinstance(worker_connector, ECCPUConnector)
                assert worker_connector.connector_worker is not None

                event = Mock(spec=torch.Event)
                event.query.return_value = False
                event.elapsed_time.return_value = 0.0
                monkeypatch.setattr(torch, "Event", Mock(return_value=event))
                monkeypatch.setattr(torch.Tensor, "record_stream", Mock())
                monkeypatch.setattr(
                    "vllm.distributed.ec_transfer.ec_connector.cpu.worker.swap_blocks_batch",
                    Mock(),
                )
                model = config.model_config
                encoder_cache = {
                    "image": torch.zeros(
                        (1, model.get_inputs_embeds_size()), dtype=model.dtype
                    )
                }
                worker = ActiveECConnector(config, encoder_cache)
                assert worker.no_forward(save_step).ec_connector_output is None
                encoder_cache.clear()
                event.query.return_value = True
                scheduler.update_from_output(idle, worker.no_forward(idle))
            finally:
                ensure_ec_transfer_shutdown()

        output = scheduler.schedule()
        assert output.num_scheduled_tokens == {request.request_id: 4}
        meta = output.ec_connector_metadata
        assert isinstance(meta, ECCPUConnectorMetadata)
        if reset:
            assert output.scheduled_encoder_inputs == {request.request_id: [0]}
            assert not meta.loads
        else:
            assert not output.scheduled_encoder_inputs
            assert meta.loads["image"][1] == save.saves["image"]
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("ec_role", ["ec_producer", "ec_both"])
def test_ec_producer_republishes_runner_hit_after_cpu_eviction(ec_role):
    """A runner hit reserves a new CPU save without encoding or loading again."""
    scheduler, connector = _make_eccpu_scheduler(ec_role, cpu_blocks=2)
    request, replacement, repeat = create_requests(
        num_requests=3,
        num_tokens=8,
        mm_hashes_list=[["cached-image"], ["replacement-image"], ["cached-image"]],
        mm_positions=[
            [PlaceholderRange(offset=0, length=1)],
            [PlaceholderRange(offset=0, length=2)],
            [PlaceholderRange(offset=0, length=1)],
        ],
    )

    def save_completed(req):
        connector.update_state_after_alloc(req, 0)
        metadata = connector.build_connector_meta(SchedulerOutput.make_empty())
        mm_hash = req.mm_features[0].identifier
        assert mm_hash in metadata.saves
        connector.update_connector_output(
            ECConnectorOutput(
                ec_connector_worker_meta=ECCPUWorkerMetadata(completed_saves=[mm_hash])
            )
        )

    try:
        manager = scheduler.encoder_cache_manager
        manager.allocate(request, 0)
        manager.free(request)
        save_completed(request)
        save_completed(replacement)
        assert connector.connector_scheduler._cache.get("cached-image") is None
        assert manager.get_cached_num_encoder_embeds(request, 0) == 1

        scheduler.add_request(request)
        output = scheduler.schedule()
        assert output.num_scheduled_tokens[request.request_id] == 8
        assert output.scheduled_encoder_inputs == {}
        assert "cached-image" in output.ec_connector_metadata.saves
        assert output.ec_connector_metadata.loads == {}
        entry = connector.connector_scheduler._cache.get("cached-image")
        assert entry is not None and not entry.ready

        connector.update_connector_output(
            ECConnectorOutput(
                ec_connector_worker_meta=ECCPUWorkerMetadata(
                    completed_saves=["cached-image"]
                )
            )
        )
        assert entry.ready
        scheduler.add_request(repeat)
        output = scheduler.schedule()
        assert output.num_scheduled_tokens[repeat.request_id] == 8
        metadata = output.ec_connector_metadata
        assert metadata.saves == {}
        assert metadata.loads == {}
    finally:
        connector.shutdown()


def _make_ec_publication_scheduler(monkeypatch, cpu_blocks):
    from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler import ECCPUScheduler

    monkeypatch.setenv("VLLM_EC_SIDE_CHANNEL_HOST", "127.0.0.1")
    monkeypatch.setenv("VLLM_EC_SIDE_CHANNEL_PORT", "0")
    data = Mock()
    data.get_new_notifs.return_value = {}
    data.region_in_use.return_value = False
    monkeypatch.setattr(ECCPUScheduler, "_create_data_transport", lambda *_: data)
    config = ECTransferConfig(
        ec_connector="ECCPUConnector",
        ec_role="ec_producer",
        ec_connector_extra_config={
            "ec_cpu_bytes": cpu_blocks * 8192,
            "ec_enable_p2p": True,
        },
    )
    config.mm_encoder_output_widths = {"image": 4096}
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        use_ec_connector=config,
        mm_encoder_only=True,
    )
    connector = scheduler.ec_connector
    assert isinstance(connector, ECCPUConnector)
    return scheduler, connector


def _complete_ec_saves(connector, *hashes):
    connector.update_connector_output(
        ECConnectorOutput(
            ec_connector_worker_meta=ECCPUWorkerMetadata(completed_saves=list(hashes))
        )
    )


def _seed_ec_publication_entry(connector, request):
    connector.update_state_after_alloc(request, 0)
    metadata = connector.build_connector_meta(SchedulerOutput.make_empty())
    mm_hash = request.mm_features[0].identifier
    assert metadata.saves.keys() == {mm_hash}
    _complete_ec_saves(connector, mm_hash)


def test_ec_encoder_producer_rejects_cpu_embed_count_mismatch(monkeypatch):
    scheduler, connector = _make_ec_publication_scheduler(monkeypatch, cpu_blocks=2)
    matching = _create_mm_request_with_embedding_positions(
        "matching", "reused-uuid", [True, False]
    )
    mismatched = _create_mm_request_with_embedding_positions(
        "mismatched", "reused-uuid", [True, True]
    )
    try:
        _seed_ec_publication_entry(connector, matching)
        scheduler.add_request(matching)
        scheduler.add_request(mismatched)
        output = scheduler.schedule()
        assert set(output.num_scheduled_tokens) == {matching.request_id}
        assert not output.scheduled_encoder_inputs
        assert not output.ec_connector_metadata.saves
        assert mismatched.request_id in scheduler.encoder_cache_mismatch_reqs

        outputs = scheduler.update_from_output(
            output, make_empty_encoder_model_runner_output(output)
        )
        assert mismatched.status == RequestStatus.FINISHED_ERROR
        results = {
            result.request_id: result
            for result in outputs[matching.client_index].outputs
        }
        assert results[mismatched.request_id].finish_reason == FinishReason.ERROR
        assert not results[mismatched.request_id].ec_transfer_params
        assert results[matching.request_id].ec_transfer_params["reused-uuid"][
            "shape"
        ] == [1, 4096]
    finally:
        connector.shutdown()


def test_ec_encoder_producer_omits_descriptor_for_incompatible_cpu_entry(monkeypatch):
    _, connector = _make_ec_publication_scheduler(monkeypatch, cpu_blocks=2)
    matching = _create_mm_request_with_embedding_positions(
        "matching", "reused-uuid", [True, False]
    )
    mismatched = _create_mm_request_with_embedding_positions(
        "mismatched", "reused-uuid", [True, True]
    )
    try:
        _seed_ec_publication_entry(connector, matching)
        _, params = connector.request_finished(mismatched)
        descriptor = params["reused-uuid"]
        assert descriptor["metadata"] == {}
        assert not {"peer_host", "peer_port", "size_bytes", "shape"} & descriptor.keys()
    finally:
        connector.shutdown()


@pytest.mark.parametrize("split_request", [False, True])
def test_ec_encoder_producer_keeps_row_identity_after_pin_reclamation(
    monkeypatch, split_request
):
    scheduler, connector = _make_ec_publication_scheduler(monkeypatch, cpu_blocks=2)
    uuid = "reused"
    if split_request:
        scheduler.scheduler_config.long_prefill_token_threshold = 2
        (old,) = create_requests(
            num_requests=1,
            num_tokens=4,
            req_ids=["old"],
            mm_hashes_list=[[uuid, uuid]],
            mm_positions=[
                [
                    PlaceholderRange(
                        offset=0, length=2, is_embed=torch.tensor([True, False])
                    ),
                    PlaceholderRange(offset=2, length=2),
                ]
            ],
        )
        incompatible = old
    else:
        old = _create_mm_request_with_embedding_positions("old", uuid, [True])
        incompatible = _create_mm_request_with_embedding_positions(
            "incompatible", uuid, [True, True]
        )
    cold = _create_mm_request_with_embedding_positions("cold", "cold", [True, True])
    try:
        _seed_ec_publication_entry(connector, old)
        scheduler.add_request(old)
        scheduler.add_request(cold)
        first = scheduler.schedule()
        assert first.scheduled_encoder_inputs == {"cold": [0]}
        assert first.ec_connector_metadata.saves.keys() == {"cold"}
        state = connector.connector_scheduler
        assert state._cache.get(uuid) is None
        assert not state._publication_pins
        _complete_ec_saves(connector, "cold")

        if not split_request:
            scheduler.add_request(incompatible)
        second = scheduler.schedule()
        assert incompatible.request_id in scheduler.encoder_cache_mismatch_reqs
        assert not second.scheduled_encoder_inputs
        assert not second.ec_connector_metadata.saves
        first_results = scheduler.update_from_output(
            first, make_empty_encoder_model_runner_output(first)
        )
        second_results = scheduler.update_from_output(
            second, make_empty_encoder_model_runner_output(second)
        )
        results = {
            result.request_id: result
            for outputs in (first_results, second_results)
            for client in outputs.values()
            for result in client.outputs
        }
        error = results[incompatible.request_id]
        assert error.finish_reason == FinishReason.ERROR
        assert not error.ec_transfer_params
        if not split_request:
            result = results[old.request_id]
            assert "peer_host" not in result.ec_transfer_params[uuid]
        assert not state._publication_rows
    finally:
        connector.shutdown()


def test_ec_encoder_producer_rejected_lookup_does_not_change_eviction(monkeypatch):
    scheduler, connector = _make_ec_publication_scheduler(monkeypatch, cpu_blocks=2)
    seed, valid, gpu_only, cold = create_requests(
        num_requests=4,
        num_tokens=8,
        mm_hashes_list=[["a"], ["b"], ["d"], ["c"]],
        mm_positions=[[PlaceholderRange(offset=0, length=1)]] * 4,
    )
    (invalid,) = create_requests(
        num_requests=1,
        num_tokens=8,
        req_ids=["invalid"],
        mm_hashes_list=[["a", "d"]],
        mm_positions=[
            [PlaceholderRange(offset=0, length=1), PlaceholderRange(offset=1, length=2)]
        ],
    )
    try:
        _seed_ec_publication_entry(connector, seed)
        _seed_ec_publication_entry(connector, valid)
        scheduler.encoder_cache_manager.allocate(gpu_only, 0)
        for request in (valid, invalid, cold):
            scheduler.add_request(request)
        output = scheduler.schedule()
        assert invalid.request_id in scheduler.encoder_cache_mismatch_reqs
        assert invalid.request_id not in output.num_scheduled_tokens
        assert output.ec_connector_metadata.saves.keys() == {"c"}
        state = connector.connector_scheduler
        assert invalid.request_id not in state._publication_pins
        assert state._cache.get("a") is None
        outputs = scheduler.update_from_output(
            output, make_empty_encoder_model_runner_output(output)
        )
        results = {
            result.request_id: result for result in outputs[valid.client_index].outputs
        }
        assert results[invalid.request_id].finish_reason == FinishReason.ERROR
        assert results[valid.request_id].ec_transfer_params["b"]["peer_port"] > 0
        assert not state._publication_pins
        assert not state._publication_rows
    finally:
        connector.shutdown()


def test_ec_encoder_producer_reclaims_one_sufficient_publication_pin(monkeypatch):
    scheduler, connector = _make_ec_publication_scheduler(monkeypatch, cpu_blocks=3)
    small = _create_mm_request_with_embedding_positions("small", "small", [True])
    large = _create_mm_request_with_embedding_positions("large", "large", [True, True])
    cold = _create_mm_request_with_embedding_positions("cold", "cold", [True, True])
    try:
        _seed_ec_publication_entry(connector, small)
        _seed_ec_publication_entry(connector, large)
        for request in (small, large, cold):
            scheduler.add_request(request)
        output = scheduler.schedule()
        assert output.ec_connector_metadata.saves.keys() == {"cold"}
        state = connector.connector_scheduler
        assert state._publication_pins == {"small": {"small"}}
        outputs = scheduler.update_from_output(
            output, make_empty_encoder_model_runner_output(output)
        )
        results = {
            result.request_id: result for result in outputs[small.client_index].outputs
        }
        assert results["small"].ec_transfer_params["small"]["peer_port"] > 0
        assert "peer_port" not in results["large"].ec_transfer_params["large"]
        assert not state._publication_pins
    finally:
        connector.shutdown()


def test_ec_encoder_producer_waiting_retry_does_not_pin_until_admitted(monkeypatch):
    scheduler, connector = _make_ec_publication_scheduler(monkeypatch, cpu_blocks=1)
    request = _create_mm_request_with_embedding_positions("waiting", "cached", [True])
    try:
        _seed_ec_publication_entry(connector, request)
        scheduler.add_request(request)
        state = connector.connector_scheduler
        with monkeypatch.context() as admission:
            admission.setattr(
                scheduler.kv_cache_manager, "allocate_slots", lambda *a, **kw: None
            )
            for _ in range(2):
                assert not scheduler.schedule().num_scheduled_tokens
                assert not state._publication_pins
                assert not state._publication_rows
        output = scheduler.schedule()
        assert output.num_scheduled_tokens.keys() == {"waiting"}
        assert state._publication_pins == {"waiting": {"cached"}}
        scheduler.finish_requests("waiting", RequestStatus.FINISHED_ABORTED)
        assert not state._publication_pins
        assert not state._publication_rows
    finally:
        connector.shutdown()


@pytest.mark.parametrize(
    "outcome", ["publish", "abort", "reset", "reset-with-pin", "reset-with-pin-publish"]
)
def test_ec_encoder_producer_reuses_ready_cpu_entry(monkeypatch, outcome):
    """A ready producer CPU hit needs no runner-cache entry or transfer to HBM."""
    scheduler, connector = _make_ec_publication_scheduler(monkeypatch, cpu_blocks=1)
    cached, repeat, cold, fresh = create_requests(
        num_requests=4,
        num_tokens=8,
        mm_hashes_list=[["cached"], ["cached"], ["cold"], ["cached"]],
        mm_positions=[[PlaceholderRange(offset=0, length=1)]] * 4,
    )
    try:
        _seed_ec_publication_entry(connector, cached)
        if outcome == "reset":
            scheduler.reset_encoder_cache()
        scheduler.add_request(repeat)
        output = scheduler.schedule()
        metadata = output.ec_connector_metadata
        assert isinstance(metadata, ECCPUConnectorMetadata)
        assert metadata.loads == {}
        if outcome == "reset":
            assert output.scheduled_encoder_inputs == {repeat.request_id: [0]}
            assert metadata.saves.keys() == {"cached"}
            _complete_ec_saves(connector, "cached")
            scheduler.update_from_output(
                output, make_empty_encoder_model_runner_output(output)
            )
            assert repeat.is_finished()
            # Simulate GPU eviction while retaining the newly saved CPU entry.
            scheduler.encoder_cache_manager.reset()
            scheduler.add_request(fresh)
            output = scheduler.schedule()
            assert output.scheduled_encoder_inputs == {}
            metadata = output.ec_connector_metadata
            assert isinstance(metadata, ECCPUConnectorMetadata)
            assert not metadata.saves and not metadata.loads
            return

        assert metadata.saves == {}

        assert output.scheduled_encoder_inputs == {}
        assert (
            scheduler.encoder_cache_manager.get_cached_num_encoder_embeds(repeat, 0)
            is None
        )
        # The ordinary cache allocator cannot evict a live publication pin.
        cache = connector.connector_scheduler._cache
        assert cache.alloc("cold", 1) is None
        if outcome.startswith("reset-with-pin"):
            scheduler.reset_encoder_cache()
            assert cache.get("cached") is None
            assert connector.get_cache_publication_rows(cached, 0) is None
        if outcome in ("abort", "reset-with-pin"):
            scheduler.finish_requests(repeat.request_id, RequestStatus.FINISHED_ABORTED)
        else:
            outputs = scheduler.update_from_output(
                output, make_empty_encoder_model_runner_output(output)
            )
            assert repeat.is_finished()
            [result] = outputs[repeat.client_index].outputs
            assert result.ec_transfer_params is not None
            descriptor = result.ec_transfer_params["cached"]
            if outcome == "reset-with-pin-publish":
                assert not {"peer_host", "peer_port", "size_bytes"} & descriptor.keys()
                assert descriptor["metadata"] == {}
                assert cache.get("cached") is None
            else:
                assert descriptor["size_bytes"] == 8192
                assert descriptor["peer_port"] > 0

        connector.update_state_after_alloc(cold, 0)
        assert (
            "cold" in connector.build_connector_meta(SchedulerOutput.make_empty()).saves
        )
    finally:
        connector.shutdown()


@pytest.mark.parametrize(
    "read_held", [False, True], ids=["publication-only", "read-held"]
)
def test_ec_encoder_producer_saves_same_uuid_before_reset_request_finishes(
    monkeypatch, read_held
):
    scheduler, connector = _make_ec_publication_scheduler(monkeypatch, cpu_blocks=2)
    old, fresh = create_requests(
        num_requests=2,
        num_tokens=8,
        mm_hashes_list=[["cached"], ["cached"]],
        mm_positions=[[PlaceholderRange(offset=0, length=1)]] * 2,
    )
    try:
        _seed_ec_publication_entry(connector, old)
        cache = connector.connector_scheduler._cache
        if read_held:
            entry = cache.pin_if_ready("cached")
            assert entry is not None and entry.ready
        scheduler.add_request(old)
        old_output = scheduler.schedule()
        assert not old_output.scheduled_encoder_inputs
        assert not old.is_finished()

        scheduler.reset_encoder_cache()
        assert not connector.connector_scheduler._publication_rows
        scheduler.add_request(fresh)
        fresh_output = scheduler.schedule()
        assert fresh_output.scheduled_encoder_inputs == {fresh.request_id: [0]}
        assert fresh_output.ec_connector_metadata.saves.keys() == (
            set() if read_held else {"cached"}
        )
        assert not old.is_finished()

        if read_held:
            assert cache.get("cached") is entry and entry.stale
            cache.unpin("cached")
            assert cache.get("cached") is None
        else:
            _complete_ec_saves(connector, "cached")
        scheduler.update_from_output(
            old_output, make_empty_encoder_model_runner_output(old_output)
        )
        assert old.is_finished()
        if not read_held:
            entry = cache.get("cached")
            assert entry is not None and entry.evictable
        scheduler.update_from_output(
            fresh_output, make_empty_encoder_model_runner_output(fresh_output)
        )
        assert fresh.is_finished()
    finally:
        connector.shutdown()


def test_ec_encoder_producer_shared_cpu_entry_survives_peer_abort(monkeypatch):
    """One pin per request protects a shared entry until the last descriptor."""
    scheduler, connector = _make_ec_publication_scheduler(monkeypatch, cpu_blocks=1)
    aborted, survivor = create_requests(
        num_requests=2,
        num_tokens=8,
        mm_hashes_list=[["cached"], ["cached", "cached"]],
        mm_positions=[
            [PlaceholderRange(offset=0, length=1)],
            [PlaceholderRange(offset=i, length=1) for i in range(2)],
        ],
    )
    try:
        _seed_ec_publication_entry(connector, aborted)
        scheduler.add_request(aborted)
        scheduler.add_request(survivor)
        output = scheduler.schedule()
        assert output.scheduled_encoder_inputs == {}
        assert set(output.num_scheduled_tokens) == {
            aborted.request_id,
            survivor.request_id,
        }
        scheduler.finish_requests(aborted.request_id, RequestStatus.FINISHED_ABORTED)

        cache = connector.connector_scheduler._cache
        assert cache.alloc("cold", 1) is None
        outputs = scheduler.update_from_output(
            output, make_empty_encoder_model_runner_output(output)
        )
        [result] = outputs[survivor.client_index].outputs
        assert survivor.is_finished()
        assert result.ec_transfer_params is not None
        assert result.ec_transfer_params["cached"]["peer_port"] > 0

        # A redundant pin for the duplicate hash would prevent reclaiming it.
        assert cache.alloc("cold", 1) is not None
    finally:
        connector.shutdown()


def test_ec_encoder_producer_mixed_cpu_hits_under_pressure(monkeypatch):
    """One cold item fits per step while the ready CPU hit stays publishable."""
    scheduler, connector = _make_ec_publication_scheduler(monkeypatch, cpu_blocks=2)
    scheduler.max_num_encoder_input_tokens = 1
    (request,) = create_requests(
        num_requests=1,
        num_tokens=8,
        mm_hashes_list=[["cached", "first", "second"]],
        mm_positions=[[PlaceholderRange(offset=i, length=1) for i in range(3)]],
    )
    try:
        _seed_ec_publication_entry(connector, request)
        scheduler.add_request(request)
        for idx, cold in enumerate(("first", "second"), start=1):
            output = scheduler.schedule()
            assert output.scheduled_encoder_inputs == {request.request_id: [idx]}
            metadata = output.ec_connector_metadata
            assert isinstance(metadata, ECCPUConnectorMetadata)
            assert not metadata.loads
            assert metadata.saves.keys() == {cold}
            assert (
                scheduler.encoder_cache_manager.get_cached_num_encoder_embeds(
                    request, 0
                )
                is None
            )
            _complete_ec_saves(connector, cold)
            outputs = scheduler.update_from_output(
                output, make_empty_encoder_model_runner_output(output)
            )
            assert request.is_finished() == (idx == 2)

        [result] = outputs[request.client_index].outputs
        assert result.ec_transfer_params is not None
        assert result.ec_transfer_params["cached"]["peer_port"] > 0
        assert result.ec_transfer_params["second"]["peer_port"] > 0
        assert "peer_port" not in result.ec_transfer_params["first"]

        # A two-block allocation can reclaim the full CPU cache after completion.
        (replacement,) = create_requests(
            num_requests=1,
            num_tokens=8,
            mm_hashes_list=[["replacement"]],
            mm_positions=[[PlaceholderRange(offset=0, length=2)]],
        )
        connector.update_state_after_alloc(replacement, 0)
        assert (
            len(
                connector.build_connector_meta(SchedulerOutput.make_empty()).saves[
                    "replacement"
                ]
            )
            == 2
        )
    finally:
        connector.shutdown()


@pytest.mark.parametrize(
    ("same_request", "num_hits", "read_held"),
    [
        (True, 1, False),
        (False, 1, False),
        (False, 1, True),
        (False, 2, False),
        (False, 2, True),
    ],
    ids=[
        "same-request",
        "separate-requests",
        "read-held",
        "shared",
        "shared-read-held",
    ],
)
def test_ec_encoder_producer_cold_save_can_displace_publication_pin(
    monkeypatch, same_request, num_hits, read_held
):
    scheduler, connector = _make_ec_publication_scheduler(monkeypatch, cpu_blocks=2)
    hit = PlaceholderRange(offset=0, length=1)
    cold = PlaceholderRange(offset=1 if same_request else 0, length=2)
    requests = create_requests(
        num_requests=1 if same_request else num_hits + 1,
        num_tokens=8,
        mm_hashes_list=(
            [["cached", "cold"]]
            if same_request
            else [["cached"]] * num_hits + [["cold"]]
        ),
        mm_positions=[[hit, cold]] if same_request else [[hit]] * num_hits + [[cold]],
    )
    try:
        _seed_ec_publication_entry(connector, requests[0])
        connector_scheduler = connector.connector_scheduler
        cache = connector_scheduler._cache
        if read_held:
            cache.pin("cached")  # Model the independent NIXL READ grant.
        for request in requests:
            scheduler.add_request(request)
        output = scheduler.schedule()
        cold_index = 1 if same_request else 0
        assert output.scheduled_encoder_inputs == {
            requests[-1].request_id: [cold_index]
        }
        metadata = output.ec_connector_metadata
        assert isinstance(metadata, ECCPUConnectorMetadata)
        assert not metadata.loads
        assert metadata.saves.keys() == (set() if read_held else {"cold"})
        expected_pins = (
            {request.request_id: {"cached"} for request in requests[:-1]}
            if read_held
            else {}
        )
        assert connector_scheduler._publication_pins == expected_pins
        if not read_held:
            _complete_ec_saves(connector, "cold")
        outputs = scheduler.update_from_output(
            output, make_empty_encoder_model_runner_output(output)
        )
        results = {
            result.request_id: result.ec_transfer_params
            for result in outputs[requests[0].client_index].outputs
        }
        cold_params = results[requests[-1].request_id]
        assert cold_params is not None
        for request in requests[:num_hits]:
            hit_params = results[request.request_id]
            assert hit_params is not None
            assert ("peer_port" in hit_params["cached"]) == read_held
        assert not connector_scheduler._publication_pins
        if read_held:
            assert "peer_port" not in cold_params["cold"]
            assert cache.alloc("probe", 2) is None
            cache.unpin("cached")
            assert cache.alloc("probe", 2) is not None
        else:
            assert cold_params["cold"]["size_bytes"] == 2 * 8192
            assert cold_params["cold"]["peer_port"] > 0
    finally:
        connector.shutdown()


def test_ec_encoder_producer_republish_can_displace_publication_pin(monkeypatch):
    scheduler, connector = _make_ec_publication_scheduler(monkeypatch, cpu_blocks=2)
    (request,) = create_requests(
        num_requests=1,
        num_tokens=8,
        mm_hashes_list=[["cpu-only", "hbm-only"]],
        mm_positions=[
            [PlaceholderRange(offset=0, length=1), PlaceholderRange(offset=1, length=2)]
        ],
    )
    try:
        _seed_ec_publication_entry(connector, request)
        manager = scheduler.encoder_cache_manager
        manager.allocate(request, 1)
        manager.free(request)
        scheduler.add_request(request)

        output = scheduler.schedule()
        metadata = output.ec_connector_metadata
        assert isinstance(metadata, ECCPUConnectorMetadata)
        assert not metadata.loads
        assert metadata.saves.keys() == {"hbm-only"}
        assert len(metadata.saves["hbm-only"]) == 2

        _complete_ec_saves(connector, "hbm-only")
        outputs = scheduler.update_from_output(
            output, make_empty_encoder_model_runner_output(output)
        )
        [result] = outputs[request.client_index].outputs
        assert result.ec_transfer_params is not None
        assert "peer_port" not in result.ec_transfer_params["cpu-only"]
        assert result.ec_transfer_params["cpu-only"]["metadata"] == {}
        assert result.ec_transfer_params["hbm-only"]["peer_port"] > 0
        assert output.scheduled_encoder_inputs == {}
    finally:
        connector.shutdown()


@pytest.mark.parametrize("cpu_blocks", [1, 2])
def test_ec_republish_preserves_selected_cpu_load(cpu_blocks):
    """A runner hit can only republish using space left after pinning loads."""
    scheduler, connector = _make_eccpu_scheduler("ec_both", cpu_blocks)
    cpu_hashes = ["cpu-only", "evictable"][:cpu_blocks]
    seed, request = create_requests(
        num_requests=2,
        num_tokens=8,
        mm_hashes_list=[cpu_hashes, ["cpu-only", "runner-only"]],
        mm_positions=[
            [PlaceholderRange(offset=i, length=1) for i in range(cpu_blocks)],
            [PlaceholderRange(offset=i, length=1) for i in range(2)],
        ],
    )

    try:
        for i in range(cpu_blocks):
            connector.update_state_after_alloc(seed, i)
        metadata = connector.build_connector_meta(SchedulerOutput.make_empty())
        assert metadata.saves.keys() == set(cpu_hashes)
        connector.update_connector_output(
            ECConnectorOutput(
                ec_connector_worker_meta=ECCPUWorkerMetadata(completed_saves=cpu_hashes)
            )
        )
        manager = scheduler.encoder_cache_manager
        manager.allocate(request, 1)
        manager.free(request)

        scheduler.add_request(request)
        output = scheduler.schedule()

        assert output.num_scheduled_tokens == {request.request_id: 8}
        assert output.scheduled_encoder_inputs == {}
        metadata = output.ec_connector_metadata
        assert metadata.loads.keys() == {"cpu-only"}
        assert metadata.saves.keys() == ({"runner-only"} if cpu_blocks == 2 else set())
    finally:
        connector.shutdown()


@pytest.mark.parametrize("masked_prefix", [False, True])
def test_ec_republish_waits_for_chunk_with_embeddings(masked_prefix):
    """A runner hit is republished only when the chunk uses its embeddings."""
    scheduler, connector = _make_eccpu_scheduler(
        "ec_both",
        cpu_blocks=2,
        max_num_seqs=1,
        max_num_batched_tokens=4,
        max_model_len=64,
    )
    position = (
        PlaceholderRange(
            offset=2,
            length=4,
            is_embed=torch.tensor([False, False, True, True]),
        )
        if masked_prefix
        else PlaceholderRange(offset=4, length=2)
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=8,
        mm_hashes_list=[["runner-only"]],
        mm_positions=[[position]],
    )

    try:
        manager = scheduler.encoder_cache_manager
        manager.allocate(request, 0)
        manager.free(request)
        scheduler.add_request(request)

        first = scheduler.schedule()
        assert first.num_scheduled_tokens == {request.request_id: 4}
        assert first.scheduled_encoder_inputs == {}
        assert first.ec_connector_metadata.saves == {}

        second = scheduler.schedule()
        assert second.num_scheduled_tokens == {request.request_id: 4}
        assert second.scheduled_encoder_inputs == {}
        assert second.ec_connector_metadata.loads == {}
        assert second.ec_connector_metadata.saves.keys() == {"runner-only"}
    finally:
        connector.shutdown()


def test_encoder_instance_defers_stop_until_prompt_is_consumed():
    """An encoder instance must not finish a request that has not encoded yet.

    When the encoder cache cannot admit the multi-modal item, the scheduler
    schedules only the tokens before it. Finishing that step would hand the
    client a successful completion for a request whose image was never
    encoded, so no embedding is ever published to the EC connector.
    """
    scheduler = create_scheduler(
        max_num_seqs=8,
        max_num_batched_tokens=1024,
        use_ec_connector=True,
        ec_role="ec_producer",
    )
    request = _make_encoder_instance_request(scheduler)
    req_id = request.request_id

    # Encoder budget exhausted: the item cannot be admitted this step.
    scheduler.encoder_cache_manager.can_allocate = lambda *a, **k: False

    output = scheduler.schedule()
    assert output.num_scheduled_tokens[req_id] > 0
    assert not output.scheduled_encoder_inputs.get(req_id)
    assert output.num_scheduled_tokens[req_id] < request.num_prompt_tokens

    scheduler.update_from_output(
        output,
        make_empty_encoder_model_runner_output(output),
    )

    assert not request.is_finished(), (
        "request finished before its image was encoded, so no embedding was "
        "published to the EC connector"
    )
    assert request.num_output_tokens == 0

    # With the budget restored the item is encoded and only then does the
    # request finish.
    del scheduler.encoder_cache_manager.can_allocate  # unshadow the real method

    output = scheduler.schedule()
    assert output.scheduled_encoder_inputs.get(req_id) == [0]

    scheduler.update_from_output(
        output,
        make_empty_encoder_model_runner_output(output),
    )
    assert request.is_finished()


def test_encoder_instance_finishes_request_once_prompt_is_consumed():
    """The unblocked path completes in a single step, without sampling."""
    scheduler = create_scheduler(
        max_num_seqs=8,
        max_num_batched_tokens=1024,
        use_ec_connector=True,
        ec_role="ec_producer",
    )
    request = _make_encoder_instance_request(scheduler)
    req_id = request.request_id

    output = scheduler.schedule()
    assert output.scheduled_encoder_inputs.get(req_id) == [0]
    assert output.num_scheduled_tokens[req_id] == request.num_prompt_tokens

    scheduler.update_from_output(
        output,
        make_empty_encoder_model_runner_output(output),
    )
    assert request.status == RequestStatus.FINISHED_STOPPED
    # The encoder instance publishes an embedding, not tokens.
    assert request.num_output_tokens == 0


@pytest.mark.parametrize("ec_role", ["ec_producer", "ec_consumer"])
def test_encoder_input_skipped_when_connector_already_has_the_item(ec_role: str):
    """Neither role re-encodes what the connector already holds.

    For a consumer the item is loaded; for a producer there is nothing left to
    do at all -- it published that embedding earlier (or a sibling encoder did),
    so a second ViT pass would be pure waste. Reached on any repeat: a second
    chat turn re-sending its image, a sibling encoder behind the proxy's
    round-robin, or a restart that kept the shared storage.

    Pinned because the obvious "fix" for the encoder-instance crash this used to
    cause is to make the producer encode anyway; the crash belongs to the worker
    (an encoder instance must not gather embeddings it never needed), and paying
    for it here would cost every deployment a redundant encode.
    """
    scheduler = create_scheduler(
        max_num_seqs=8,
        max_num_batched_tokens=1024,
        use_ec_connector=True,
        ec_role=ec_role,
    )
    request = _make_encoder_instance_request(scheduler)
    req_id = request.request_id
    assert scheduler.ec_connector is not None
    scheduler.ec_connector.has_cache_item = (  # type: ignore[method-assign]
        lambda *a, **k: True
    )

    output = scheduler.schedule()

    assert output.num_scheduled_tokens[req_id] > 0
    assert not output.scheduled_encoder_inputs.get(req_id)


def test_diffusion_canvas_width_defaults_to_the_served_canvas():
    def req(extra):
        return SimpleNamespace(sampling_params=SimpleNamespace(extra_args=extra))

    assert diffusion_canvas_width(req(None), 64) == 64
    assert diffusion_canvas_width(req({}), 64) == 64
    assert diffusion_canvas_width(req({"diffusion_canvas_length": 16}), 64) == 16
    assert diffusion_canvas_width(SimpleNamespace(sampling_params=None), 64) == 64


def _diffusion_request(req_id: str, extra_args: dict) -> Request:
    (request,) = create_requests(
        num_requests=1, num_tokens=8, max_tokens=64, req_ids=[req_id]
    )
    assert request.sampling_params is not None
    request.sampling_params.extra_args = extra_args
    return request


def _diffusion_scheduler(async_scheduling: bool = True, **kwargs) -> DiffusionScheduler:
    scheduler_cls = DiffusionAsyncScheduler if async_scheduling else DiffusionScheduler
    scheduler = create_scheduler(
        async_scheduling=async_scheduling,
        diffusion_canvas_length=8,
        scheduler_cls=scheduler_cls,
        **kwargs,
    )
    assert isinstance(scheduler, scheduler_cls)
    return scheduler


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_diffusion_scheduler_is_selected_by_default(async_scheduling):
    config = create_scheduler(
        async_scheduling=async_scheduling, diffusion_canvas_length=8
    ).vllm_config.scheduler_config
    assert config.get_scheduler_cls() is (
        DiffusionAsyncScheduler if config.async_scheduling else DiffusionScheduler
    )


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_diffusion_prompt_logprobs_arrive_with_first_tokens(async_scheduling, tmp_path):
    """Prompt scores must not create a token-free first output."""
    OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained(tmp_path)
    scheduler = _diffusion_scheduler(
        async_scheduling=async_scheduling,
        model=str(tmp_path),
        skip_tokenizer_init=True,
    )
    (request,) = create_requests(
        num_requests=1, num_tokens=8, max_tokens=2, prompt_logprobs=0
    )
    scheduler.add_request(request)
    scores = LogprobsTensors(
        logprob_token_ids=torch.ones(7, 1, dtype=torch.int64),
        logprobs=torch.full((7, 1), -1.0),
        selected_token_ranks=torch.ones(7, dtype=torch.int64),
    )
    outputs = scheduler.update_from_output(
        scheduler.schedule(),
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[]],
            prompt_logprobs_dict={request.request_id: scores},
        ),
    )
    assert not any(client.outputs for client in outputs.values())
    assert request.status == RequestStatus.RUNNING

    scheduler.update_draft_token_ids(DraftTokenIds([request.request_id], [[1] * 8]))
    first = scheduler.update_from_output(
        scheduler.schedule(),
        ModelRunnerOutput(req_ids=[request.request_id], sampled_token_ids=[[1]]),
    )
    (output,) = first[request.client_index].outputs
    assert output.new_token_ids == [1]
    assert output.new_prompt_logprobs_tensors is scores
    assert output.prefill_stats is not None
    assert output.finish_reason is None
    scheduler.update_draft_token_ids(DraftTokenIds([request.request_id], [[2] * 8]))
    final = scheduler.update_from_output(
        scheduler.schedule(),
        ModelRunnerOutput(req_ids=[request.request_id], sampled_token_ids=[[2]]),
    )
    (output,) = final[request.client_index].outputs
    assert output.new_token_ids == [2]
    assert output.new_prompt_logprobs_tensors is None
    assert output.prefill_stats is None
    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED


def test_diffusion_admission_covers_the_canvas_of_a_single_token_request():
    """A diffusion prefill samples no token, so even `max_tokens=1` needs room
    for a canvas step."""
    # 32 usable slots hold the prompt but not the prompt and its canvas.
    scheduler = _diffusion_scheduler(async_scheduling=False, num_blocks=3)
    [request] = create_requests(num_requests=1, num_tokens=30, max_tokens=1)
    scheduler.add_request(request)
    assert not scheduler.schedule().num_scheduled_tokens


def test_diffusion_scheduler_narrows_the_canvas_per_request():
    scheduler = _diffusion_scheduler()
    wide = _diffusion_request("wide", {})
    narrow = _diffusion_request("narrow", {"diffusion_canvas_length": 4})
    scheduler.add_request(wide)
    scheduler.add_request(narrow)

    # The prefill step lays down the served canvas as placeholders.
    scheduler.schedule()
    output = scheduler.schedule()
    assert output.scheduled_spec_decode_tokens["wide"] == [-1] * 8
    assert output.scheduled_spec_decode_tokens["narrow"] == [-1] * 4
    assert output.num_scheduled_tokens["narrow"] == 4
    assert narrow.num_output_placeholders == 4


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_diffusion_scheduler_trims_full_width_worker_drafts(async_scheduling):
    """Padded worker drafts must be narrowed before scheduling."""
    scheduler = _diffusion_scheduler(async_scheduling=async_scheduling)
    wide = _diffusion_request("wide", {})
    narrow = _diffusion_request("narrow", {"diffusion_canvas_length": 4})
    for request in (wide, narrow):
        scheduler.add_request(request)
    prefill = scheduler.schedule()
    _model_output(scheduler, prefill, [[], []])

    tokens = [-1] * 8
    drafts = DraftTokenIds(["wide", "narrow"], [tokens.copy(), tokens.copy()])
    if async_scheduling:
        output = scheduler.schedule()
        scheduler.update_draft_token_ids_in_output(drafts, output)
    else:
        scheduler.update_draft_token_ids(drafts)
        output = scheduler.schedule()

    assert output.scheduled_spec_decode_tokens == {
        "wide": tokens,
        "narrow": tokens[:4],
    }
    assert output.num_scheduled_tokens == {"wide": 8, "narrow": 4}


@pytest.mark.parametrize(
    "sampled, expected_status",
    [
        pytest.param([], RequestStatus.RUNNING, id="denoising"),
        pytest.param([1] * 4, RequestStatus.FINISHED_LENGTH_CAPPED, id="final"),
    ],
)
def test_sync_diffusion_step_commits_only_emitted_tokens(sampled, expected_status):
    """An empty denoising step reuses the canvas; a completed read emits it."""
    scheduler = _diffusion_scheduler(async_scheduling=False)
    request = _diffusion_request(
        "read", {"diffusion_canvas_length": 4, "diffusion_read_only": True}
    )
    assert request.sampling_params is not None
    request.max_tokens = request.sampling_params.max_tokens = 4
    scheduler.add_request(request)
    _model_output(scheduler, scheduler.schedule(), [[]])

    scheduler.update_draft_token_ids(
        DraftTokenIds([request.request_id], [list(range(8))])
    )
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {request.request_id: 4}
    _model_output(scheduler, output, [sampled])

    assert request.num_computed_tokens == request.num_prompt_tokens + len(sampled)
    assert list(request.output_token_ids) == sampled
    assert request.status == expected_status


def test_diffusion_scheduler_defers_a_read_with_every_step_in_flight():
    scheduler = _diffusion_scheduler()
    one = _diffusion_request(
        "one", {"diffusion_read_only": True, "diffusion_max_steps": 1}
    )
    two = _diffusion_request(
        "two", {"diffusion_read_only": True, "diffusion_max_steps": 2}
    )
    # Only reads are deferred. A capped generation keeps its extra async step.
    gen = _diffusion_request("gen", {"diffusion_max_steps": 1})
    for request in (one, two, gen):
        scheduler.add_request(request)

    scheduler.schedule()
    assert set(scheduler.schedule().num_scheduled_tokens) == {"one", "two", "gen"}
    assert one.num_output_placeholders == 8
    assert set(scheduler.schedule().num_scheduled_tokens) == {"two", "gen"}
    assert set(scheduler.schedule().num_scheduled_tokens) == {"gen"}
    # The deferral is renewed every call.
    assert set(scheduler.schedule().num_scheduled_tokens) == {"gen"}


def test_diffusion_read_deferral_keeps_a_longer_pp_wait():
    scheduler = _diffusion_scheduler(pipeline_parallel_size=3)
    read = _diffusion_request(
        "read", {"diffusion_read_only": True, "diffusion_max_steps": 1}
    )
    scheduler.add_request(read)

    scheduler.schedule()
    assert read.next_decode_eligible_step == 4
    for _ in range(2):
        assert "read" not in scheduler.schedule().num_scheduled_tokens
    assert "read" in scheduler.schedule().num_scheduled_tokens
    assert read.next_decode_eligible_step == 7
    # Deferring this step alone would ask for 6. The PP wait to 7 stands.
    assert "read" not in scheduler.schedule().num_scheduled_tokens
    assert read.next_decode_eligible_step == 7


def _skip_drafts_per_step(
    num_requests: int, num_tokens: int, max_tokens: int, num_steps: int = 2
) -> list[bool]:
    """SchedulerOutput.skip_drafts for each step, with 64-token chunks."""
    scheduler = create_scheduler(num_speculative_tokens=2, max_num_batched_tokens=64)
    # As for a drafter on the V2 model runner (the ngram config reserves no
    # lookahead slots, which disables the check).
    scheduler.can_skip_drafts = True
    for request in create_requests(num_requests, num_tokens, max_tokens=max_tokens):
        scheduler.add_request(request)
    skip_drafts = []
    for _ in range(num_steps):
        output = scheduler.schedule()
        skip_drafts.append(output.skip_drafts)
        req_ids = list(output.num_scheduled_tokens)
        requests = [scheduler.requests[req_id] for req_id in req_ids]
        model_runner_output = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[
                [] if r.num_computed_tokens < r.num_tokens else [100] for r in requests
            ],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )
        scheduler.update_from_output(output, model_runner_output)
    return skip_drafts


def test_skip_drafts_only_when_no_request_can_use_them():
    # A non-final chunk drafts nothing; a final chunk that samples the last of
    # max_tokens finishes the request.
    assert _skip_drafts_per_step(1, num_tokens=100, max_tokens=1) == [True, True]
    # The final chunk's drafts are verified by the next decode step.
    assert _skip_drafts_per_step(1, num_tokens=100, max_tokens=2) == [True, False]
    # One request finishes its prompt next to the other's non-final chunk.
    assert _skip_drafts_per_step(2, num_tokens=40, max_tokens=2, num_steps=1) == [False]


def test_drafts_unused_with_async_placeholders():
    """The predicate must assume that all in-flight drafts are rejected."""
    scheduler = create_scheduler(num_speculative_tokens=2)
    (request,) = create_requests(num_requests=1, num_tokens=16, max_tokens=3)

    # Non-final prefill chunk: no sample, drafts unusable.
    assert scheduler._drafts_unused(request, 0, 8)
    # Final prefill chunk with max_tokens=3: drafts usable.
    assert not scheduler._drafts_unused(request, 0, 16)

    # Sync decode: 2 of 3 output tokens verified; this step must finish.
    request.append_output_token_ids(100)
    request.append_output_token_ids(101)
    assert scheduler._drafts_unused(request, 17, 1)
    # Only 1 verified output: this step may or may not finish.
    (request,) = create_requests(num_requests=1, num_tokens=16, max_tokens=3)
    request.append_output_token_ids(100)
    assert not scheduler._drafts_unused(request, 16, 1)

    # Async decode, 1 verified output and one in-flight step (1 sample +
    # 1 draft placeholder): worst case still reaches 3 = max_tokens.
    request.num_output_placeholders = 2
    assert scheduler._drafts_unused(request, 18, 3)
    # 0 verified outputs: worst case gives only 2 tokens, not guaranteed.
    (request,) = create_requests(num_requests=1, num_tokens=16, max_tokens=3)
    request.num_output_placeholders = 2
    assert not scheduler._drafts_unused(request, 17, 3)

    # Depth > 2: 1 verified + 2 in-flight steps + this step = max_tokens.
    (request,) = create_requests(num_requests=1, num_tokens=16, max_tokens=4)
    request.append_output_token_ids(100)
    request.num_output_placeholders = 4
    request.num_output_placeholder_steps = 2
    assert scheduler._drafts_unused(request, 21, 3)
    # With one of them in flight, it may not.
    request.num_output_placeholders = 2
    request.num_output_placeholder_steps = 1
    assert not scheduler._drafts_unused(request, 19, 3)


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_cpu_encoder_input_updates_wait_for_completed_prefill(async_scheduling):
    """In-flight chunks cannot release pixels or another occurrence of a hash."""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        async_scheduling=async_scheduling,
        max_num_batched_tokens=8,
        max_num_seqs=1,
        max_model_len=128,
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=64,
        mm_hashes_list=[["same", "same"]],
        mm_positions=[
            [
                PlaceholderRange(offset=0, length=8),
                PlaceholderRange(offset=32, length=8),
            ]
        ],
    )
    scheduler.add_request(request)
    first = scheduler.schedule()
    second = scheduler.schedule()
    assert first.encoder_input_updates == second.encoder_input_updates == {}
    scheduler.update_from_output(
        first,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    third = scheduler.schedule()
    assert third.encoder_input_updates == {request.request_id: {0: None}}
    assert all(feature.data is not None for feature in request.mm_features)
    assert scheduler.schedule().encoder_input_updates == {}


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_cpu_encoder_input_updates_resume_and_abort(async_scheduling):
    """A real forced preemption reinstalls replay inputs and abort clears state."""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        async_scheduling=async_scheduling,
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=200,
        mm_positions=[[PlaceholderRange(offset=0, length=100)]],
    )
    scheduler.add_request(request)
    first = scheduler.schedule()
    model_output = ModelRunnerOutput(
        req_ids=[request.request_id],
        sampled_token_ids=[[1]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(first, model_output)
    second = scheduler.schedule()
    assert second.encoder_input_updates == {request.request_id: {0: None}}
    scheduler.update_from_output(second, model_output)
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    resumed = scheduler.schedule()
    assert not resumed.scheduled_encoder_inputs
    assert resumed.scheduled_new_reqs[0].mm_features[0].data is None
    assert request.mm_features[0].data is not None
    assert resumed.encoder_input_updates == {}
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert request.request_id not in scheduler.requests
    assert scheduler.schedule().encoder_input_updates == {}


@pytest.mark.parametrize("cache_hit", [None, "encoder", "prefix"])
def test_cpu_encoder_input_updates_resend_after_kv_load_failure(cache_hit):
    """A sync KV load failure preempts the request and resends its pixels."""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        enable_prefix_caching=cache_hit == "prefix",
    )
    warmup, request = create_requests(
        num_requests=2,
        num_tokens=64,
        same_prompt=True,
        mm_hashes_list=[["image"], ["image"]],
        mm_positions=[[PlaceholderRange(offset=0, length=8)]] * 2,
    )
    if cache_hit:
        scheduler.add_request(warmup)
        warmup_output = scheduler.schedule()
        scheduler.update_from_output(
            warmup_output,
            ModelRunnerOutput(
                req_ids=[warmup.request_id],
                sampled_token_ids=[[1]],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )
        scheduler.finish_requests(warmup.request_id, RequestStatus.FINISHED_ABORTED)
    scheduler.add_request(request)
    first = scheduler.schedule()
    assert (first.scheduled_new_reqs[0].mm_features[0].data is None) == bool(cache_hit)
    model_output = ModelRunnerOutput(
        req_ids=[request.request_id],
        sampled_token_ids=[[1]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(first, model_output)
    second = scheduler.schedule()
    assert second.encoder_input_updates == (
        {} if cache_hit else {request.request_id: {0: None}}
    )
    # Evict the GPU embedding so the replay must encode, not hit that cache.
    scheduler.reset_encoder_cache()
    invalid_block = scheduler.kv_cache_manager.get_block_ids(request.request_id)[0][0]
    scheduler.update_from_output(
        second,
        dataclasses.replace(
            model_output,
            kv_connector_output=KVConnectorOutput(invalid_block_ids={invalid_block}),
        ),
    )
    assert request.num_computed_tokens == 0
    replay = scheduler.schedule()
    # The preempted request is reinstalled, pixels included.
    [resent] = replay.scheduled_new_reqs
    assert resent.mm_features[0].data is not None
    assert replay.scheduled_encoder_inputs == {request.request_id: [0]}
    assert replay.encoder_input_updates == {}
    scheduler.update_from_output(replay, model_output)
    assert scheduler.schedule().encoder_input_updates == {request.request_id: {0: None}}


@pytest.mark.parametrize("reuse_shm", [False, True])
def test_cpu_encoder_input_updates_preserve_shm_handles(reuse_shm):
    """Only tensor payloads participate; SHM ACK descriptors are untouched."""
    scheduler = create_scheduler(model="llava-hf/llava-1.5-7b-hf")
    (request,) = create_requests(
        num_requests=1,
        num_tokens=64,
        mm_positions=[
            [
                PlaceholderRange(offset=0, length=8),
                PlaceholderRange(offset=16, length=8),
            ]
        ],
    )
    handle = MultiModalKwargsItem(
        {
            key: MultiModalFieldElem(data=value, field=MultiModalBatchedField())
            for key, value in {
                "address": 0,
                "monotonic_id": 0,
                "signature": [0],
            }.items()
        }
    )
    request.mm_features[0].data = handle
    if reuse_shm:
        request.mm_features[1].shm_encoder_input_source = 0
    scheduler.add_request(request)
    first = scheduler.schedule()
    scheduler.update_from_output(
        first,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[1]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    expected = {} if reuse_shm else {request.request_id: {1: None}}
    assert scheduler.schedule().encoder_input_updates == expected
    assert request.mm_features[0].data is handle


def test_reset_encoder_cache_publishes_clear_event_while_idle():
    """An idle engine must publish `AllECCleared` on reset.

    `update_from_output` is the only place that normally drains EC events, and
    it never runs while the engine is idle, so the reset has to flush its own.
    """
    scheduler = create_scheduler()
    scheduler.encoder_cache_manager = EncoderCacheManager(
        cache_size=100, enable_events=True
    )
    publisher = Mock()
    scheduler.ec_event_publisher = publisher

    scheduler.reset_encoder_cache()

    publisher.publish.assert_called_once()
    batch = publisher.publish.call_args.args[0]
    assert batch.events == [AllECCleared()]


def test_ec_store_events_published_with_the_step_that_creates_them():
    """A step's `ECStored` must not be advertised with an earlier step's output.

    Async scheduling runs `schedule()` for the next step before the current
    step's output arrives, so publishing whatever the cache manager queued would
    advertise embeddings that are not cached yet.
    """
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=1024,
        max_model_len=2048,
        encoder_cache_size=2048,
    )
    scheduler.encoder_cache_manager.enable_events = True
    publisher = Mock()
    scheduler.ec_event_publisher = publisher

    request = create_requests(
        1,
        num_tokens=2000,
        req_ids=["request"],
        mm_hashes_list=[["img_a", "img_b"]],
        mm_positions=[[PlaceholderRange(0, 576), PlaceholderRange(1200, 576)]],
    )[0]
    scheduler.add_request(request)

    first_output = scheduler.schedule()
    assert first_output.scheduled_encoder_inputs == {"request": [0]}
    # Schedule the next chunk before the first one has produced its output.
    second_output = scheduler.schedule()
    assert second_output.scheduled_encoder_inputs == {"request": [1]}

    _model_output(scheduler, first_output, [[]])
    published = [call.args[0].events for call in publisher.publish.call_args_list]
    assert published == [[ECStored(mm_hashes=["img_a"], medium="GPU")]]

    _model_output(scheduler, second_output, [[]])
    published = [call.args[0].events for call in publisher.publish.call_args_list]
    assert published == [
        [ECStored(mm_hashes=["img_a"], medium="GPU")],
        [ECStored(mm_hashes=["img_b"], medium="GPU")],
    ]


def test_ec_eviction_discarded_when_encoder_input_is_missing():
    """Rejecting a request with missing input leaves the encoder cache intact."""
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_batched_tokens=1024,
        max_model_len=1024,
        encoder_cache_size=576,
        use_ec_connector=True,
        ec_role="ec_consumer",
    )
    manager = scheduler.encoder_cache_manager
    cached, missing = create_requests(
        2,
        num_tokens=manager.cache_size,
        mm_hashes_list=[["cached"], ["missing"]],
        mm_positions=[[PlaceholderRange(0, manager.cache_size)]] * 2,
    )
    assert manager.can_allocate(cached, 0, manager.cache_size, 0)
    manager.allocate(cached, 0)
    manager.free(cached)
    manager.enable_events = True
    publisher = Mock()
    scheduler.ec_event_publisher = publisher

    missing.mm_features[0].data = None
    scheduler.add_request(missing)
    output = scheduler.schedule()
    assert output.total_num_scheduled_tokens == 0
    assert output.free_encoder_mm_hashes == []
    assert manager.get_cached_num_encoder_embeds(cached, 0) == manager.cache_size

    scheduler.update_from_output(output, make_empty_encoder_model_runner_output(output))
    publisher.publish.assert_not_called()


def test_waiting_skip_does_not_inflate_encoder_decoder_free_slots():
    """Skipping an encoder-decoder request on num_new_tokens == 0 must not
    call EncoderDecoderCacheManager.free() and inflate num_free_slots."""
    scheduler = _create_encoder_decoder_scheduler(max_num_batched_tokens=1000)
    manager = scheduler.encoder_cache_manager
    cache_size = manager.cache_size

    r1, r2 = create_requests(
        2,
        num_tokens=10,
        mm_hashes_list=[["enc_1"], ["enc_2"]],
        mm_positions=[[PlaceholderRange(0, 600)]] * 2,
    )
    scheduler.add_request(r1)
    scheduler.add_request(r2)

    output = scheduler.schedule()
    assert list(output.num_scheduled_tokens.keys()) == [r1.request_id]
    assert r2 in scheduler.waiting
    assert manager.num_free_slots == cache_size


@pytest.mark.parametrize(
    ("num_blocks", "expect_scheduled"), [(10, False), (30, False), (10000, True)]
)
def test_kv_allocation_failure_does_not_inflate_encoder_decoder_free_slots(
    num_blocks: int, expect_scheduled: bool
):
    """A waiting encoder-decoder request that fails KV allocation must not
    call EncoderDecoderCacheManager.free() and inflate num_free_slots."""
    scheduler = _create_encoder_decoder_scheduler(
        num_blocks=num_blocks, max_num_batched_tokens=1000
    )
    manager = scheduler.encoder_cache_manager
    cache_size = manager.cache_size

    # 600 encoder tokens need 38 cross-attention blocks of size 16.
    request = create_requests(
        1,
        num_tokens=10,
        mm_hashes_list=[["enc"]],
        mm_positions=[[PlaceholderRange(0, 600)]],
    )[0]
    scheduler.add_request(request)

    output = scheduler.schedule()
    assert (request.request_id in output.num_scheduled_tokens) == expect_scheduled
    assert (request in scheduler.waiting) != expect_scheduled
    assert manager.num_free_slots == cache_size


def _run_prefill_to_first_token(
    scheduler: Scheduler, requests: list[Request], max_steps: int = 100
) -> dict[str, list[tuple[int, int]]]:
    """Advance scheduler until every request finishes prefill and record each
    request's prefill chunk (start, end) ranges."""
    for req in requests:
        scheduler.add_request(req)
    chunks: dict[str, list[tuple[int, int]]] = {req.request_id: [] for req in requests}
    for _ in range(max_steps):
        if all(req.num_output_tokens > 0 for req in requests):
            return chunks
        out = scheduler.schedule()
        assert out.total_num_scheduled_tokens > 0, (
            f"Scheduler stalled before prefills finished: {chunks}"
        )
        req_ids = list(out.num_scheduled_tokens)
        sampled_token_ids = []
        for req_id, num_tokens in out.num_scheduled_tokens.items():
            req = scheduler.requests[req_id]
            end = req.num_computed_tokens
            if req.num_output_tokens == 0:
                chunks[req_id].append((end - num_tokens, end))
            sampled_token_ids.append([0] if end >= req.num_tokens else [])
        scheduler.update_from_output(
            out,
            ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled_token_ids),
        )
    raise AssertionError(f"Prefills did not finish within {max_steps} steps: {chunks}")


@pytest.mark.parametrize("block_size", [16, 128])
@pytest.mark.parametrize("enable_prefix_caching", [False, True])
def test_bi_chunked_prefill_aligns_intermediate_chunks_with_active_decodes(
    monkeypatch, block_size: int, enable_prefix_caching: bool
):
    """Under VLLM_BATCH_INVARIANT=1, active decode tokens reduce the remaining
    token budget; intermediate prefill chunks must still end on block_size
    multiples while final prefill chunks and decode steps stay untouched."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    budget = block_size * 4
    scheduler = create_scheduler(
        block_size=block_size,
        max_num_batched_tokens=budget,
        max_model_len=block_size * 16,
        max_num_seqs=8,
        enable_chunked_prefill=True,
        enable_prefix_caching=enable_prefix_caching,
    )

    # Start 3 active decoding requests so remaining budget per step is
    # `budget - 3` (not divisible by block_size).
    decoders = create_requests(
        num_requests=3,
        num_tokens=block_size // 2,
        max_tokens=16,
        block_size=block_size,
        req_ids=["dec0", "dec1", "dec2"],
    )
    _run_prefill_to_first_token(scheduler, decoders)

    # Admit two long prefills alongside the active decodes; their intermediate
    # chunks would otherwise cut at `budget - 3`, `2 * (budget - 3)`, etc.
    prompt_len = block_size * 7 + 37
    prefills = create_requests(
        num_requests=2,
        num_tokens=prompt_len,
        max_tokens=4,
        block_size=block_size,
        req_ids=["pref0", "pref1"],
    )
    chunks = _run_prefill_to_first_token(scheduler, prefills)

    for req_id in ("pref0", "pref1"):
        req_chunks = chunks[req_id]
        assert len(req_chunks) >= 2, req_chunks
        # Every intermediate chunk end must be strictly aligned to block_size.
        for _, end in req_chunks[:-1]:
            assert end % block_size == 0, f"{req_id} misaligned chunk: {req_chunks}"
        # Final chunk reaches exact prompt_len without truncation.
        assert req_chunks[-1][1] == prompt_len


def test_bi_chunked_prefill_disabled_when_env_off(monkeypatch):
    """When VLLM_BATCH_INVARIANT=0, scheduler preserves unaligned chunking."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    block_size = 128
    scheduler = create_scheduler(
        block_size=block_size,
        max_num_batched_tokens=512,
        max_model_len=2048,
        max_num_seqs=8,
        enable_chunked_prefill=True,
    )
    decoders = create_requests(
        num_requests=3,
        num_tokens=32,
        max_tokens=16,
        block_size=block_size,
        req_ids=["d0", "d1", "d2"],
    )
    _run_prefill_to_first_token(scheduler, decoders)

    (long_req,) = create_requests(
        num_requests=1,
        num_tokens=900,
        max_tokens=4,
        block_size=block_size,
        req_ids=["long"],
    )
    chunks = _run_prefill_to_first_token(scheduler, [long_req])
    # First chunk consumes the full remaining budget (512 - 3 = 509).
    assert chunks["long"][0] == (0, 509)


def test_bi_chunked_prefill_prefix_caching_and_unaligned_tail(monkeypatch):
    """Cached prefix hit + chunked suffix keeps intermediate cuts block-aligned
    and schedules the unaligned final suffix intact."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    block_size = 128
    scheduler = create_scheduler(
        block_size=block_size,
        max_num_batched_tokens=300,
        max_model_len=2048,
        max_num_seqs=4,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
    )
    # Warm the prefix cache with 256 tokens (2 full blocks).
    (warm,) = create_requests(
        num_requests=1,
        num_tokens=300,
        max_tokens=1,
        block_size=block_size,
        same_prompt=True,
        req_ids=["warm"],
    )
    _run_prefill_to_first_token(scheduler, [warm])

    # New request shares the first 256 tokens and extends to 700 tokens.
    (child,) = create_requests(
        num_requests=1,
        num_tokens=700,
        max_tokens=2,
        block_size=block_size,
        same_prompt=True,
        req_ids=["child"],
    )
    chunks = _run_prefill_to_first_token(scheduler, [child])["child"]
    assert chunks[0][0] == 256
    for _, end in chunks[:-1]:
        assert end % block_size == 0, chunks
    assert chunks[-1][1] == 700


def test_bi_chunked_prefill_no_livelock_when_budget_smaller_than_block_size(
    monkeypatch,
):
    """Degenerate configs where max_num_batched_tokens < block_size or
    long_prefill_token_threshold < block_size must not livelock."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    block_size = 128

    # Case 1: max_num_batched_tokens < block_size.
    sched_small_budget = create_scheduler(
        block_size=block_size,
        max_num_batched_tokens=64,
        max_model_len=512,
        max_num_seqs=4,
        enable_chunked_prefill=True,
    )
    (req1,) = create_requests(
        num_requests=1, num_tokens=200, max_tokens=2, block_size=block_size
    )
    chunks1 = _run_prefill_to_first_token(sched_small_budget, [req1])[req1.request_id]
    assert chunks1[-1][1] == 200

    # Case 2: long_prefill_token_threshold < block_size with 2 concurrent requests.
    sched_small_thresh = create_scheduler(
        block_size=block_size,
        max_num_batched_tokens=512,
        long_prefill_token_threshold=64,
        max_model_len=1024,
        max_num_seqs=4,
        enable_chunked_prefill=True,
    )
    reqs2 = create_requests(
        num_requests=2,
        num_tokens=200,
        max_tokens=2,
        block_size=block_size,
        req_ids=["t0", "t1"],
    )
    chunks2 = _run_prefill_to_first_token(sched_small_thresh, reqs2)
    assert chunks2["t0"][-1][1] == 200
    assert chunks2["t1"][-1][1] == 200


def test_bi_chunked_prefill_defers_until_budget_allows_aligned_chunk(monkeypatch):
    """When another prefill transiently leaves remaining budget < block_size,
    a waiting long prefill defers for that step rather than scheduling a
    misaligned chunk, then advances on block boundaries once the transient
    prefill finishes and running decodes leave enough budget."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    block_size = 128
    scheduler = create_scheduler(
        block_size=block_size,
        max_num_batched_tokens=256,
        max_model_len=1024,
        max_num_seqs=4,
        enable_chunked_prefill=True,
    )
    # Step 1: `first` consumes 180 prefill tokens, transiently leaving 76 < 128
    # for `long_req`. Once `first` enters decode on step 2 (1 token/step), 255
    # tokens remain per step, so `long_req` advances strictly on block_size=128
    # boundaries instead of splitting at 76.
    (first,) = create_requests(
        num_requests=1,
        num_tokens=180,
        max_tokens=4,
        block_size=block_size,
        req_ids=["first"],
    )
    (long_req,) = create_requests(
        num_requests=1,
        num_tokens=300,
        max_tokens=2,
        block_size=block_size,
        req_ids=["long"],
    )
    chunks = _run_prefill_to_first_token(scheduler, [first, long_req])["long"]
    # Step 1 defers `long` instead of taking a misaligned 76-token cut; step 2
    # takes aligned (0, 128) under 255 remaining budget; step 3 finishes the
    # remaining 172 tokens in one final chunk (128, 300).
    assert chunks == [(0, 128), (128, 300)]


def test_bi_chunked_prefill_no_starvation_with_running_decode(monkeypatch):
    """Prefills must not starve behind a long-running decode when the budget
    remaining after running decodes cannot reach the next aligned boundary or
    prefill_end (regression test for #77479 review feedback)."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")

    def _run_with_running_decode(
        *,
        block_size: int,
        budget: int,
        probe_len: int,
        pca: int,
        enable_pc: bool,
        dec_max_tokens: int = 200,
    ) -> tuple[int, int]:
        mamba_layer_config = None
        if pca > 1:
            mamba_spec = MambaSpec(
                block_size=block_size, shapes=((1, 1),), dtypes=(torch.float32,)
            )
            mamba_layer_config = MambaManager.layer_config(
                mamba_spec,
                enable_prefix_caching=enable_pc,
                num_prefill_checkpoint_blocks=1 if enable_pc else 0,
                prefill_checkpoint_alignment=pca,
                prefill_chunk_alignment=pca,
            )
        sched = create_scheduler(
            block_size=block_size,
            max_num_batched_tokens=budget,
            max_model_len=max(4096, probe_len + 256),
            max_num_seqs=4,
            enable_chunked_prefill=True,
            enable_prefix_caching=enable_pc,
            mamba_layer_config=mamba_layer_config,
        )
        (dec,) = create_requests(
            num_requests=1,
            num_tokens=32,
            max_tokens=dec_max_tokens,
            block_size=block_size,
            req_ids=["dec"],
        )
        sched.add_request(dec)
        out = sched.schedule()
        sched.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=list(out.num_scheduled_tokens), sampled_token_ids=[[0]]
            ),
        )

        (probe,) = create_requests(
            num_requests=1,
            num_tokens=probe_len,
            max_tokens=2,
            block_size=block_size,
            req_ids=["probe"],
        )
        sched.add_request(probe)
        stalled_steps = 0
        for step in range(2, dec_max_tokens + 20):
            out = sched.schedule()
            if "probe" not in out.num_scheduled_tokens and probe.num_output_tokens == 0:
                stalled_steps += 1
            req_ids = list(out.num_scheduled_tokens)
            sampled = [
                [0]
                if sched.requests[rid].num_computed_tokens
                >= sched.requests[rid].num_tokens
                else []
                for rid in req_ids
            ]
            sched.update_from_output(
                out, ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled)
            )
            if probe.num_output_tokens > 0:
                return step, stalled_steps
        raise AssertionError("Probe prefill did not complete")

    # Hybrid GDN-like geometry (block_size=576, prefill_chunk_alignment=64) at
    # budget=512 with a 200-token decode: 512-token prompt must not wait until
    # step 201 for the decode to finish.
    first_step, stalled = _run_with_running_decode(
        block_size=576, budget=512, probe_len=512, pca=64, enable_pc=True
    )
    assert stalled == 0 and first_step <= 5

    # Large-block hybrid with prefix caching off: covers waiting-phase (512, 0)
    # and running-phase (960, 448), (1408, 896), (1856, 1344), (2304, 1792).
    for probe_len in (512, 960, 1408, 1856, 2304):
        first_step, stalled = _run_with_running_decode(
            block_size=4096, budget=512, probe_len=probe_len, pca=64, enable_pc=False
        )
        assert stalled == 0 and first_step <= 10, (probe_len, first_step, stalled)

    # Dense Transformer with budget == block_size and a running decode.
    first_step, stalled = _run_with_running_decode(
        block_size=128,
        budget=128,
        probe_len=300,
        pca=1,
        enable_pc=False,
        dec_max_tokens=50,
    )
    assert stalled == 0 and first_step <= 5


def test_bi_chunked_prefill_budget_length_sweep_no_decode_starvation():
    """Parameter sweep of (budget, length) with an active decode confirms zero
    stalls and preserved block alignment whenever post-decode budget allows."""
    for block_size, pca, lookahead, budgets, lengths in (
        (576, 64, 1, range(129, 700, 7), range(65, 1300, 11)),
        (4096, 64, 1, range(129, 700, 11), range(65, 2400, 17)),
        (128, 1, 1, range(16, 400, 5), range(1, 700, 7)),
        (576, 64, 3, range(132, 700, 13), range(65, 1300, 19)),
    ):
        dummy = object.__new__(Scheduler)
        dummy.block_size = block_size
        dummy.prefill_chunk_alignment = pca
        dummy.num_prefill_lookahead = lookahead
        dummy.need_mamba_block_aligned_split = False
        dummy.scheduler_config = SimpleNamespace(disable_chunked_mm_input=False)
        for budget in budgets:
            dummy.max_num_scheduled_tokens = budget
            avail = budget - 1  # 1 running decode
            for length in lengths:
                req = SimpleNamespace(
                    num_prompt_tokens=length,
                    num_tokens=length,
                    has_encoder_inputs=False,
                )
                computed = 0
                while computed < length:
                    n = min(length - computed, avail)
                    n = dummy._clip_prefill_chunk_end(req, computed, n)
                    if n == 0:
                        break
                    n = dummy._bi_block_aligned_split(
                        req, computed, n, available_step_budget=avail
                    )
                    assert n > 0, (block_size, pca, lookahead, budget, length, computed)
                    if computed + n < length and avail >= block_size and pca == 1:
                        assert (computed + n) % block_size == 0
                    computed += n


def test_bi_chunked_prefill_with_spec_decode_and_pp_microbatch(monkeypatch):
    """Speculative decode steps stay intact, and PPMicrobatchCap is disabled
    when BI block-aligned chunked prefill is active."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    block_size = 64
    scheduler = create_scheduler(
        block_size=block_size,
        max_num_batched_tokens=256,
        max_model_len=1024,
        max_num_seqs=4,
        enable_chunked_prefill=True,
        num_speculative_tokens=3,
        pipeline_parallel_size=2,
    )
    assert scheduler.pp_microbatch_cap is None

    (dec,) = create_requests(
        num_requests=1,
        num_tokens=32,
        max_tokens=8,
        block_size=block_size,
        req_ids=["dec"],
    )
    _run_prefill_to_first_token(scheduler, [dec])

    (pref,) = create_requests(
        num_requests=1,
        num_tokens=300,
        max_tokens=2,
        block_size=block_size,
        req_ids=["pref"],
    )
    chunks = _run_prefill_to_first_token(scheduler, [pref])["pref"]
    for _, end in chunks[:-1]:
        assert end % block_size == 0, chunks
    assert chunks[-1][1] == 300


def test_bi_chunked_prefill_preserves_alignment_after_encoder_cap(monkeypatch):
    """Multimodal encoder budget caps must not produce misaligned intermediate
    prefill chunks, and must not livelock when an encoder cap is smaller than
    block_size."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    block_size = 64
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        block_size=block_size,
        max_num_batched_tokens=1024,
        max_model_len=2048,
        max_num_seqs=4,
        enable_chunked_prefill=True,
    )
    scheduler.max_num_encoder_input_tokens = 100
    reqs = create_requests(
        num_requests=2,
        num_tokens=400,
        max_tokens=2,
        block_size=block_size,
        mm_positions=[
            [PlaceholderRange(offset=0, length=100)],
            [PlaceholderRange(offset=100, length=100)],
        ],
        req_ids=["mm0", "mm1"],
    )
    chunks = _run_prefill_to_first_token(scheduler, reqs)["mm1"]
    for _, end in chunks[:-1]:
        assert end % block_size == 0, chunks
    assert chunks[-1][1] == 400

    # Encoder cap smaller than block_size (100 < 128) must not livelock.
    scheduler_large_block = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        block_size=128,
        max_num_batched_tokens=1024,
        max_model_len=2048,
        max_num_seqs=4,
        enable_chunked_prefill=True,
    )
    scheduler_large_block.max_num_encoder_input_tokens = 100
    (req_mm,) = create_requests(
        num_requests=1,
        num_tokens=400,
        max_tokens=2,
        block_size=128,
        mm_positions=[
            [
                PlaceholderRange(offset=0, length=100),
                PlaceholderRange(offset=100, length=100),
            ]
        ],
        req_ids=["mm_noloadlock"],
    )
    chunks_large = _run_prefill_to_first_token(scheduler_large_block, [req_mm])[
        "mm_noloadlock"
    ]
    assert chunks_large[-1][1] == 400


def test_bi_chunked_prefill_with_mamba_and_model_chunk_alignment(monkeypatch):
    """Combining VLLM_BATCH_INVARIANT=1 with Mamba prefix caching and a model
    prefill_chunk_alignment respects both constraints without livelock."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    block_size = 128
    mamba_spec = MambaSpec(
        block_size=block_size, shapes=((1, 1),), dtypes=(torch.float32,)
    )
    scheduler = create_scheduler(
        block_size=block_size,
        max_num_batched_tokens=300,
        max_model_len=2048,
        max_num_seqs=4,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        mamba_layer_config=MambaManager.layer_config(
            mamba_spec,
            enable_prefix_caching=True,
            num_prefill_checkpoint_blocks=1,
            prefill_checkpoint_alignment=64,
            prefill_chunk_alignment=64,
        ),
    )
    (req,) = create_requests(
        num_requests=1,
        num_tokens=400,
        max_tokens=2,
        block_size=block_size,
        req_ids=["mamba_bi"],
    )
    chunks = _run_prefill_to_first_token(scheduler, [req])["mamba_bi"]
    assert len(chunks) >= 2, chunks
    for _, end in chunks[:-1]:
        assert end % block_size == 0 and end % 64 == 0, chunks
    assert chunks[-1][1] == 400 and chunks[-1][1] - chunks[-1][0] > 1


def test_bi_chunked_prefill_resumed_request_no_deadlock(monkeypatch):
    """Preempted/resumed requests with output tokens must not deadlock solo when
    `_clip_prefill_chunk_end` forbids stopping at `prefill_end == num_tokens - 1`."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")

    # 1) Dense block_size=128, lookahead=2, budget=128, resumed 129-token req.
    sched_la = create_scheduler(
        block_size=128,
        max_num_batched_tokens=128,
        max_model_len=1024,
        max_num_seqs=4,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
    )
    sched_la.num_prefill_lookahead = 2
    (req_la,) = create_requests(
        num_requests=1,
        num_tokens=128,
        max_tokens=4,
        block_size=128,
        req_ids=["resumed_la"],
    )
    req_la.append_output_token_ids(1)
    assert req_la.num_prompt_tokens == 128 and req_la.num_tokens == 129
    target_la = req_la.num_tokens
    sched_la.add_request(req_la)
    chunks_la = []
    for _ in range(10):
        start = req_la.num_computed_tokens
        out = sched_la.schedule()
        n = out.num_scheduled_tokens.get("resumed_la", 0)
        assert n > 0, f"Deadlocked on resumed lookahead request: {chunks_la}"
        chunks_la.append((start, start + n))
        sampled = [[0]] if start + n >= target_la else [[]]
        sched_la.update_from_output(
            out, ModelRunnerOutput(req_ids=["resumed_la"], sampled_token_ids=sampled)
        )
        if start + n >= target_la:
            break
    assert chunks_la == [(0, 127), (127, 129)]

    # 2) Hybrid GDN block_size=576, pca=64, budget=512, resumed 513-token req.
    mamba_spec = MambaSpec(block_size=576, shapes=((1, 1),), dtypes=(torch.float32,))
    sched_gdn = create_scheduler(
        block_size=576,
        max_num_batched_tokens=512,
        max_model_len=2048,
        max_num_seqs=4,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        mamba_layer_config=MambaManager.layer_config(
            mamba_spec,
            enable_prefix_caching=False,
            num_prefill_checkpoint_blocks=0,
            prefill_checkpoint_alignment=64,
            prefill_chunk_alignment=64,
        ),
    )
    (req_gdn,) = create_requests(
        num_requests=1,
        num_tokens=512,
        max_tokens=4,
        block_size=576,
        req_ids=["resumed_gdn"],
    )
    req_gdn.append_output_token_ids(1)
    assert req_gdn.num_prompt_tokens == 512 and req_gdn.num_tokens == 513
    target_gdn = req_gdn.num_tokens
    sched_gdn.add_request(req_gdn)
    chunks_gdn = []
    for _ in range(10):
        start = req_gdn.num_computed_tokens
        out = sched_gdn.schedule()
        n = out.num_scheduled_tokens.get("resumed_gdn", 0)
        assert n > 0, f"Deadlocked on resumed GDN request: {chunks_gdn}"
        chunks_gdn.append((start, start + n))
        sampled = [[0]] if start + n >= target_gdn else [[]]
        sched_gdn.update_from_output(
            out, ModelRunnerOutput(req_ids=["resumed_gdn"], sampled_token_ids=sampled)
        )
        if start + n >= target_gdn:
            break
    assert chunks_gdn == [(0, 448), (448, 513)]


def test_bi_chunked_prefill_mamba_mid_block_stops_no_deadlock(monkeypatch):
    """Mandatory Mamba mid-block stops (partial cache hit tail or shared-prefix
    checkpoint) must not deadlock against BI block alignment in either waiting
    or running phases, while still preserving earlier block-aligned splits."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")

    block_size = 576
    mamba_spec = MambaSpec(
        block_size=block_size, shapes=((1, 1),), dtypes=(torch.float32,)
    )

    # 1) mamba_partial_cache_hit: hash_block_size=64 < block_size=576 without
    # internal checkpoint blocks forces a stop at 192 (waiting) and 640 (running).
    sched_partial = create_scheduler(
        block_size=block_size,
        max_num_batched_tokens=1024,
        max_model_len=2048,
        max_num_seqs=4,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        mamba_layer_config=MambaManager.layer_config(
            mamba_spec,
            enable_prefix_caching=True,
            num_prefill_checkpoint_blocks=0,
        ),
    )
    sched_partial.hash_block_size = 64
    sched_partial.mamba_partial_cache_hit = True
    sched_partial.mamba_has_prefill_checkpoint_blocks = False

    (req_wait,) = create_requests(
        num_requests=1,
        num_tokens=200,
        max_tokens=2,
        block_size=block_size,
        req_ids=["mamba_partial_wait"],
    )
    chunks_wait = _run_prefill_to_first_token(sched_partial, [req_wait])[
        "mamba_partial_wait"
    ]
    assert chunks_wait == [(0, 192), (192, 200)]

    (req_run,) = create_requests(
        num_requests=1,
        num_tokens=700,
        max_tokens=2,
        block_size=block_size,
        req_ids=["mamba_partial_run"],
    )
    chunks_run = _run_prefill_to_first_token(sched_partial, [req_run])[
        "mamba_partial_run"
    ]
    assert chunks_run == [(0, 576), (576, 640), (640, 700)]

    # 2) mamba_shared_prefix_checkpoint: junction strictly inside a block.
    sched_junc = create_scheduler(
        block_size=block_size,
        max_num_batched_tokens=1024,
        max_model_len=2048,
        max_num_seqs=4,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        mamba_layer_config=MambaManager.layer_config(
            mamba_spec,
            enable_prefix_caching=True,
            num_prefill_checkpoint_blocks=0,
        ),
    )
    sched_junc.mamba_shared_prefix_checkpoint = True
    orig_lookup = sched_junc._get_local_prefix_cache_hit
    junction_by_req = {"mamba_junc_wait": 192, "mamba_junc_run": 700}

    def _lookup_with_junction(req, max_cache_hit_length=None):
        blocks, num_local, _, divergent = orig_lookup(req, max_cache_hit_length)
        return (
            blocks,
            num_local,
            junction_by_req.get(req.request_id, 0),
            divergent,
        )

    monkeypatch.setattr(
        sched_junc, "_get_local_prefix_cache_hit", _lookup_with_junction
    )

    (req_junc_wait,) = create_requests(
        num_requests=1,
        num_tokens=300,
        max_tokens=2,
        block_size=block_size,
        req_ids=["mamba_junc_wait"],
    )
    chunks_jw = _run_prefill_to_first_token(sched_junc, [req_junc_wait])[
        "mamba_junc_wait"
    ]
    assert chunks_jw == [(0, 192), (192, 300)]

    # Junction past first block boundary: chunk 1 still aligns to block_size=576,
    # then chunk 2 advances to mandatory mid-block junction 700 in running loop.
    (req_junc_run,) = create_requests(
        num_requests=1,
        num_tokens=900,
        max_tokens=2,
        block_size=block_size,
        req_ids=["mamba_junc_run"],
    )
    chunks_jr = _run_prefill_to_first_token(sched_junc, [req_junc_run])[
        "mamba_junc_run"
    ]
    assert chunks_jr == [(0, 576), (576, 700), (700, 900)]


def test_bi_chunked_prefill_encoder_capped_not_triggered_by_clip(monkeypatch):
    """Clipping by `_clip_prefill_chunk_end` on a multimodal prompt whose
    encoder budget was untouched must not set `encoder_capped=True` and bypass
    BI block-alignment deferral (both waiting and running loops)."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    block_size = 128

    # 1) Waiting loop: text req A consumes 129 of 256 tokens, leaving 127 tokens
    # and full encoder budget for multimodal req B (128 tokens, lookahead=2).
    # `_plan_encoder_inputs` leaves 127 intact; `_clip_prefill_chunk_end` clips
    # 127 -> 126. BI alignment must defer req B instead of scheduling 126.
    sched_wait = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        block_size=block_size,
        max_num_batched_tokens=256,
        max_model_len=1024,
        max_num_seqs=4,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
    )
    sched_wait.num_prefill_lookahead = 2
    sched_wait.max_num_encoder_input_tokens = 1024
    (req_a,) = create_requests(
        num_requests=1,
        num_tokens=129,
        max_tokens=2,
        block_size=block_size,
        req_ids=["txt_a"],
    )
    (req_b,) = create_requests(
        num_requests=1,
        num_tokens=128,
        max_tokens=2,
        block_size=block_size,
        mm_positions=[[PlaceholderRange(offset=0, length=32)]],
        req_ids=["mm_b"],
    )
    sched_wait.add_request(req_a)
    sched_wait.add_request(req_b)
    out1 = sched_wait.schedule()
    assert out1.num_scheduled_tokens == {"txt_a": 129}
    sched_wait.update_from_output(
        out1, ModelRunnerOutput(req_ids=["txt_a"], sampled_token_ids=[[0]])
    )
    out2 = sched_wait.schedule()
    assert out2.num_scheduled_tokens.get("mm_b") == 128

    # 2) Running loop: multimodal req R starts a 256-token prompt (chunk 1: 128
    # tokens). On step 2, another running request consumes 129 tokens first,
    # leaving 127 tokens and full encoder budget for req R's remaining 128
    # tokens; `_clip_prefill_chunk_end` clips 127 -> 126, so BI alignment must
    # defer req R rather than scheduling an unaligned 128 -> 254 chunk.
    sched_run = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        block_size=block_size,
        max_num_batched_tokens=256,
        max_model_len=1024,
        max_num_seqs=4,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
    )
    sched_run.num_prefill_lookahead = 2
    sched_run.max_num_encoder_input_tokens = 1024
    (req_lead,) = create_requests(
        num_requests=1,
        num_tokens=257,
        max_tokens=2,
        block_size=block_size,
        req_ids=["lead"],
    )
    (req_mm_run,) = create_requests(
        num_requests=1,
        num_tokens=256,
        max_tokens=2,
        block_size=block_size,
        mm_positions=[[PlaceholderRange(offset=0, length=32)]],
        req_ids=["mm_run"],
    )
    # Step 1: lead gets 128, mm_run gets 128 (both enter running).
    sched_run.add_request(req_lead)
    sched_run.add_request(req_mm_run)
    r_out1 = sched_run.schedule()
    assert r_out1.num_scheduled_tokens == {"lead": 128, "mm_run": 128}
    sched_run.update_from_output(
        r_out1,
        ModelRunnerOutput(req_ids=["lead", "mm_run"], sampled_token_ids=[[], []]),
    )
    # Step 2: lead finishes remaining 129 tokens, leaving 127 tokens and full
    # encoder budget for mm_run (128 remaining). Must defer mm_run to step 3.
    r_out2 = sched_run.schedule()
    assert r_out2.num_scheduled_tokens == {"lead": 129}
    sched_run.update_from_output(
        r_out2, ModelRunnerOutput(req_ids=["lead"], sampled_token_ids=[[0]])
    )
    r_out3 = sched_run.schedule()
    assert r_out3.num_scheduled_tokens.get("mm_run") == 128
