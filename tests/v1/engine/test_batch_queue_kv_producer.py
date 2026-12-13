# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from concurrent.futures import Future
from typing import Any

import pytest
import torch

from vllm.config import (
    CacheConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.core import EngineCore
from vllm.v1.executor.abstract import Executor
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm.v1.worker.worker_base import CompilationTimes


class _RecordingKVConnector(KVConnectorBase_V1):
    """Minimal KV connector recording request_finished() and build_connector_meta()."""

    _deliver_kv: bool = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig | None = None,
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        self.events: list[tuple[str, Any]] = []
        self.finished_reqs: list[str] = []

    @property
    def requires_kv_delivery(self) -> bool:
        return self._deliver_kv and super().requires_kv_delivery

    def start_load_kv(self, forward_context, **kwargs) -> None:
        pass

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(self, layer_name: str, kv_layer, attn_metadata, **kwargs) -> None:
        pass

    def wait_for_save(self) -> None:
        pass

    def get_num_new_matched_tokens(self, request, num_computed_tokens: int):
        return 0, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens: int):
        pass

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        self.events.append(
            (
                "build_connector_meta",
                (
                    sorted(scheduler_output.num_scheduled_tokens),
                    list(self.finished_reqs),
                ),
            )
        )
        return KVConnectorMetadata()

    def request_finished(self, request, block_ids: list[int]):
        self.finished_reqs.append(request.request_id)
        self.events.append(("request_finished", request.request_id))
        return False, {"remote_block_ids": list(block_ids)}


class _BestEffortKVConnector(_RecordingKVConnector):
    """Best-effort cache connector (e.g. OffloadingConnector)."""

    _deliver_kv: bool = False


class _RecordingExecutor(Executor):
    """In-process stub executor that records execute_model / sample_tokens calls."""

    supports_pp: bool = True

    def _init_executor(self) -> None:
        self.events: list[tuple[str, Any]] = []
        self._last_scheduler_output: SchedulerOutput | None = None
        self._runner_seq_len: dict[str, int] = {}
        self._runner_computed: dict[str, int] = {}

    @classmethod
    def supports_async_scheduling(cls) -> bool:
        return True

    def collective_rpc(
        self,
        method,
        timeout=None,
        args=(),
        kwargs=None,
        non_block=False,
        unique_reply_rank=None,
    ):
        pp = self.parallel_config.pipeline_parallel_size
        if method == "get_kv_cache_layer_configs":
            spec = AttentionSpec(
                block_size=16,
                num_kv_heads=2,
                head_size=64,
                dtype=torch.float16,
            )
            return [{"layer0": FullAttentionManager.layer_config(spec)}] * pp
        if method == "get_supported_kv_cache_layouts":
            return [["NHD"]] * pp
        if method == "determine_available_memory":
            return [1024 * 1024 * 1024] * pp
        if method == "compile_or_warm_up_model":
            return [CompilationTimes(0.0, 0.0)] * pp
        if method == "get_kv_connector_handshake_metadata":
            return [None] * pp
        if method == "extensible_kv_cache_unsupported_reason":
            return ["stub"] * pp
        return [None] * pp

    def check_health(self) -> None:
        pass

    def execute_model(
        self, scheduler_output: SchedulerOutput, non_block: bool = False
    ) -> Any:
        self._last_scheduler_output = scheduler_output
        reqs = sorted(scheduler_output.num_scheduled_tokens)
        self.events.append(("execute_model", reqs))
        result = (
            EMPTY_MODEL_RUNNER_OUTPUT
            if scheduler_output.total_num_scheduled_tokens == 0
            else None
        )
        if not non_block:
            return result
        fut: Future[ModelRunnerOutput | None] = Future()
        fut.set_result(result)
        return fut

    def sample_tokens(
        self, grammar_output: GrammarOutput | None, non_block: bool = False
    ) -> Any:
        assert self._last_scheduler_output is not None
        so = self._last_scheduler_output
        for new_req in so.scheduled_new_reqs:
            self._runner_seq_len[new_req.req_id] = len(new_req.prefill_token_ids)
            self._runner_computed[new_req.req_id] = new_req.num_computed_tokens
        req_ids = list(so.num_scheduled_tokens)
        sampled_token_ids: list[list[int]] = []
        for req_id in req_ids:
            self._runner_computed[req_id] += so.num_scheduled_tokens[req_id]
            if self._runner_computed[req_id] >= self._runner_seq_len[req_id]:
                sampled_token_ids.append([42])
                self._runner_seq_len[req_id] += 1
            else:
                sampled_token_ids.append([])
        for req_id in so.finished_req_ids:
            self._runner_seq_len.pop(req_id, None)
            self._runner_computed.pop(req_id, None)
        output = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled_token_ids,
        )
        if not non_block:
            return output
        fut: Future[ModelRunnerOutput] = Future()
        fut.set_result(output)
        return fut


def _make_engine_core(
    *,
    kv_role: str | None = "kv_producer",
    connector_cls_name: str = "_RecordingKVConnector",
    max_num_batched_tokens: int = 64,
    max_num_seqs: int = 8,
    pipeline_parallel_size: int = 1,
) -> tuple[EngineCore, _RecordingExecutor, _RecordingKVConnector | None]:
    kv_transfer_config = (
        KVTransferConfig(
            kv_connector=connector_cls_name,
            kv_role=kv_role,
            kv_connector_module_path=__name__,
        )
        if kv_role is not None
        else None
    )
    model_config = ModelConfig(
        model="facebook/opt-125m",
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=256,
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=False),
        scheduler_config=SchedulerConfig(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            max_model_len=256,
            is_encoder_decoder=False,
            enable_chunked_prefill=True,
            async_scheduling=True,
        ),
        parallel_config=ParallelConfig(
            pipeline_parallel_size=pipeline_parallel_size,
            distributed_executor_backend=_RecordingExecutor,
        ),
        kv_transfer_config=kv_transfer_config,
    )
    # CpuPlatform.check_and_update_config disables async_scheduling; re-enable
    # it before constructing EngineCore so the real AsyncScheduler + batch_queue
    # path runs on CPU CI as well as GPU CI.
    vllm_config.scheduler_config.async_scheduling = True
    core = EngineCore(
        vllm_config=vllm_config,
        executor_class=_RecordingExecutor,
        collect_stats=False,
    )
    executor = core.model_executor
    assert isinstance(executor, _RecordingExecutor)
    connector = core.scheduler.get_kv_connector()
    assert connector is None or isinstance(connector, _RecordingKVConnector)
    return core, executor, connector


def _add_req(
    core: EngineCore,
    req_id: str,
    prompt_len: int = 64,
    max_tokens: int = 1,
    kv_transfer_params: dict[str, Any] | None = None,
) -> None:
    extra_args = (
        {"kv_transfer_params": kv_transfer_params}
        if kv_transfer_params is not None
        else None
    )
    req = EngineCoreRequest(
        request_id=req_id,
        external_req_id=req_id,
        prompt_token_ids=[1] * prompt_len,
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=max_tokens, extra_args=extra_args),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    core.add_request(*core.preprocess_add_request(req))


def test_kv_producer_drains_finishing_prefill_before_next_launch():
    """On a kv_producer, a finishing prefill step must emit outputs and call
    request_finished() before the next batch is scheduled and launched."""
    core, executor, connector = _make_engine_core(
        kv_role="kv_producer", max_num_batched_tokens=64
    )
    assert connector is not None
    timeline: list[tuple[str, Any]] = []

    orig_exec = executor.execute_model

    def _trace_exec(so, non_block=False):
        timeline.append(("execute_model", sorted(so.num_scheduled_tokens)))
        return orig_exec(so, non_block=non_block)

    orig_fin = connector.request_finished

    def _trace_fin(request, block_ids):
        timeline.append(("request_finished", request.request_id))
        return orig_fin(request, block_ids)

    executor.execute_model = _trace_exec  # type: ignore[method-assign]
    connector.request_finished = _trace_fin  # type: ignore[method-assign]

    _add_req(core, "req-0", prompt_len=64, max_tokens=1)
    _add_req(core, "req-1", prompt_len=64, max_tokens=1)

    outputs_1, executed_1 = core.step_with_batch_queue()
    assert executed_1 is True
    assert outputs_1 is not None
    finished_ids_1 = [o.request_id for o in outputs_1[0].outputs if o.finished]
    assert finished_ids_1 == ["req-0"]
    assert core.batch_queue is not None and len(core.batch_queue) == 0

    outputs_2, executed_2 = core.step_with_batch_queue()
    assert executed_2 is True
    assert outputs_2 is not None
    finished_ids_2 = [o.request_id for o in outputs_2[0].outputs if o.finished]
    assert finished_ids_2 == ["req-1"]

    # req-0 finished BEFORE req-1's execute_model was launched.
    assert timeline == [
        ("execute_model", ["req-0"]),
        ("request_finished", "req-0"),
        ("execute_model", ["req-1"]),
        ("request_finished", "req-1"),
    ]
    # Push-mode benefit: req-1's build_connector_meta already saw req-0 finished.
    meta_events = [e for e in connector.events if e[0] == "build_connector_meta"]
    assert meta_events[1] == ("build_connector_meta", (["req-1"], ["req-0"]))


def test_kv_producer_keeps_async_overlap_across_prefill_chunks():
    """Intermediate prefill chunks still overlap asynchronously; only the final
    chunk that finishes a request drains before the next request launches."""
    core, executor, connector = _make_engine_core(
        kv_role="kv_producer", max_num_batched_tokens=32
    )
    assert connector is not None
    assert core.batch_queue is not None

    _add_req(core, "req-0", prompt_len=64, max_tokens=1)
    _add_req(core, "req-1", prompt_len=64, max_tokens=1)

    # Step 1: chunk 1/2 of req-0 does NOT finish -> stays queued for async overlap.
    outputs_1, executed_1 = core.step_with_batch_queue()
    assert outputs_1 is None
    assert executed_1 is True
    assert len(core.batch_queue) == 1

    # Step 2: chunk 2/2 of req-0 overlaps with chunk 1/2, then drains chunk 1/2.
    outputs_2, executed_2 = core.step_with_batch_queue()
    assert executed_2 is True
    assert outputs_2 == {}
    assert len(core.batch_queue) == 1
    assert executor.events == [
        ("execute_model", ["req-0"]),
        ("execute_model", ["req-0"]),
    ]

    # Step 3: chunk 2/2 finishes req-0 -> drains BEFORE req-1 is launched.
    outputs_3, executed_3 = core.step_with_batch_queue()
    assert executed_3 is False
    assert outputs_3 is not None
    assert [o.request_id for o in outputs_3[0].outputs if o.finished] == ["req-0"]
    assert connector.finished_reqs == ["req-0"]
    assert len(core.batch_queue) == 0
    # req-1 was NOT launched during step 3.
    assert len(executor.events) == 2

    # Step 4: req-1 chunk 1/2 now launches and overlaps asynchronously.
    outputs_4, executed_4 = core.step_with_batch_queue()
    assert outputs_4 is None
    assert executed_4 is True
    assert executor.events[-1] == ("execute_model", ["req-1"])


def test_kv_both_only_drains_remote_decode_requests():
    """On a kv_both instance, local decode requests keep full async overlap,
    while do_remote_decode prefill handoffs drain immediately."""
    core, executor, connector = _make_engine_core(
        kv_role="kv_both", max_num_batched_tokens=64
    )
    assert connector is not None
    assert core.batch_queue is not None

    # Local request (no do_remote_decode) keeps async overlap even with max_tokens=1.
    _add_req(core, "local-0", prompt_len=64, max_tokens=1)
    _add_req(core, "local-1", prompt_len=64, max_tokens=1)

    outputs_1, executed_1 = core.step_with_batch_queue()
    assert outputs_1 is None
    assert executed_1 is True
    assert len(core.batch_queue) == 1

    # Drain local requests.
    while core.scheduler.has_requests() or core.batch_queue:
        core.step_with_batch_queue()

    # Remote-decode handoff request DOES drain immediately before next batch.
    _add_req(
        core,
        "remote-0",
        prompt_len=64,
        max_tokens=1,
        kv_transfer_params={"do_remote_decode": True},
    )
    _add_req(
        core,
        "remote-1",
        prompt_len=64,
        max_tokens=1,
        kv_transfer_params={"do_remote_decode": True},
    )

    outputs_r1, executed_r1 = core.step_with_batch_queue()
    assert executed_r1 is True
    assert outputs_r1 is not None
    assert [o.request_id for o in outputs_r1[0].outputs if o.finished] == ["remote-0"]
    assert len(core.batch_queue) == 0


@pytest.mark.parametrize(
    "kv_role,connector_cls_name,pp_size",
    [
        (None, "_RecordingKVConnector", 1),
        ("kv_consumer", "_RecordingKVConnector", 1),
        ("kv_both", "_BestEffortKVConnector", 1),
        ("kv_producer", "_RecordingKVConnector", 2),
    ],
)
def test_non_producer_and_best_effort_cache_preserve_async_overlap(
    kv_role: str | None, connector_cls_name: str, pp_size: int
):
    """Non-producer instances, best-effort caches, and PP>1 keep async overlap."""
    core, _, _ = _make_engine_core(
        kv_role=kv_role,
        connector_cls_name=connector_cls_name,
        max_num_batched_tokens=64,
        pipeline_parallel_size=pp_size,
    )
    assert core.batch_queue is not None
    _add_req(
        core,
        "req-0",
        prompt_len=64,
        max_tokens=1,
        kv_transfer_params={"do_remote_decode": True},
    )
    _add_req(
        core,
        "req-1",
        prompt_len=64,
        max_tokens=1,
        kv_transfer_params={"do_remote_decode": True},
    )

    outputs_1, executed_1 = core.step_with_batch_queue()
    assert outputs_1 is None
    assert executed_1 is True
    assert len(core.batch_queue) == 1


def test_kv_producer_mixed_batch_and_abort_drain_cleanly():
    """A mixed batch containing a finishing producer request drains before the
    next step; aborting an in-flight request drains without error."""
    core, executor, connector = _make_engine_core(
        kv_role="kv_producer", max_num_batched_tokens=48
    )
    assert connector is not None
    assert core.batch_queue is not None

    # req-0 finishes in 32 tokens; req-1 gets 16 of 32 tokens in the same batch.
    _add_req(core, "req-0", prompt_len=32, max_tokens=1)
    _add_req(core, "req-1", prompt_len=32, max_tokens=1)

    outputs_1, executed_1 = core.step_with_batch_queue()
    assert executed_1 is True
    assert outputs_1 is not None
    assert [o.request_id for o in outputs_1[0].outputs if o.finished] == ["req-0"]
    assert len(core.batch_queue) == 0

    # Queue an abort for req-1 before its final chunk finishes.
    core.aborts_queue.put_nowait(["req-1"])
    outputs_2, executed_2 = core.step_with_batch_queue()
    assert executed_2 is True
    assert len(core.batch_queue) == 0
    assert not core.scheduler.has_unfinished_requests()
