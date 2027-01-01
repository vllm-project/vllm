# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent state at the engine layer: configuration refusals, `AsyncLLM`
stream admission, validation, backpressure and lifetime, and the engine core's
preservation refusals and stream endings.

Scheduler-side rules run on a real scheduler whose only KV cache group is one
`MambaSpec` state group; engine-core rules run on a bare `EngineCoreProc`;
`AsyncLLM` runs with its real output processor over a mocked engine core whose
outputs each test feeds. Every fixture declares the turn stream mode unless a
test passes the input-driven one, so the turn-stream tests here describe turn
streams.
"""

import asyncio
import functools
import queue
from collections import deque
from collections.abc import Mapping
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import pytest
import regex as re
import torch

import vllm.v1.engine.async_llm as async_llm_module
import vllm.v1.worker.gpu.sample.logits_processor.loader as logits_loader
from tests.v1.core.test_persistent_state_scheduler import (
    INPUT_DRIVEN_FACTS,
    ROW_BOUND,
    STATE_FACTS,
    declare_state_facts,
)
from tests.v1.core.utils import (
    EOS_TOKEN_ID,
    create_requests,
    create_scheduler,
    new_kv_cache_group,
)
from vllm import ModelRegistry
from vllm.config import (
    AuxOutputConfig,
    ECTransferConfig,
    LoggingConfig,
    ParallelConfig,
    VllmConfig,
)
from vllm.config.fault_tolerance import FaultToleranceConfig
from vllm.config.kv_transfer import KVTransferConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.engine.protocol import StreamingInput
from vllm.exceptions import VLLMValidationError
from vllm.inputs import TokensPrompt
from vllm.lora.request import LoRARequest
from vllm.multimodal.cache.base import MultiModalCacheMissError
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.sampling_params import (
    RepetitionDetectionParams,
    RequestOutputKind,
    SamplingParams,
    StructuredOutputsParams,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_utils import verify_persistent_state_groups
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequest,
    EngineCoreRequestType,
    FinishReason,
)
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core import (
    CheckpointState,
    EngineCoreProc,
    EngineShutdownState,
)
from vllm.v1.engine.core_client import InprocClient, _process_utility_output
from vllm.v1.engine.exceptions import StreamAdmissionError
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

DELTA = RequestOutputKind.DELTA
STUB_ARCH = "StubPersistentStateForCausalLM"
NO_WARMUP_ARCH = "StubNoWarmupPersistentStateForCausalLM"
CHUNKED_ARCH = "StubChunkedPrefillPersistentStateForCausalLM"
INPUT_DRIVEN_ARCH = "StubInputDrivenPersistentStateForCausalLM"


def _engine_kwargs(arch: str = STUB_ARCH, **hf_overrides) -> dict:
    return dict(
        model="facebook/opt-125m",
        hf_overrides={"architectures": [arch], **hf_overrides},
        load_format="dummy",
        max_model_len=256,
        max_num_seqs=2,
    )


STATE_ENGINE_KWARGS = _engine_kwargs()


def _state_spec(**kwargs) -> MambaSpec:
    kwargs.setdefault("shapes", ((1,),))
    kwargs.setdefault("dtypes", (torch.int64,))
    kwargs.setdefault("mamba_type", MambaAttentionBackendEnum.PERSISTENT_STATE)
    kwargs.setdefault("block_size", 64)
    return MambaSpec(**kwargs)


# Configuration


def load_stub_models() -> None:
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    # The plugin registers STUB_ARCH; register it too where plugins are off.
    for arch in (STUB_ARCH, NO_WARMUP_ARCH, CHUNKED_ARCH, INPUT_DRIVEN_ARCH):
        if arch not in ModelRegistry.get_supported_archs():
            ModelRegistry.register_model(
                arch, f"vllm_add_dummy_model.my_persistent_state:{arch}"
            )


@pytest.fixture(scope="module", autouse=True)
def _load_stub_model_plugin():
    load_stub_models()


@functools.cache
def input_driven_input_processor_of_stub() -> InputProcessor:
    """The real input processor of the input-driven stub, over the config and
    tokenizer of `facebook/opt-125m` (no weights)."""
    load_stub_models()
    return InputProcessor(
        EngineArgs(**_engine_kwargs(INPUT_DRIVEN_ARCH)).create_engine_config()
    )


@pytest.mark.parametrize(
    ("option", "kwargs"),
    [
        ("enable_prefix_caching", dict(enable_prefix_caching=True)),
        (
            "kv_transfer_config",
            dict(
                kv_transfer_config=KVTransferConfig(
                    kv_connector="ExampleConnector", kv_role="kv_both"
                )
            ),
        ),
        (
            "ec_transfer_config",
            dict(
                ec_transfer_config=ECTransferConfig(
                    ec_connector="ECExampleConnector",
                    ec_role="ec_both",
                    ec_connector_extra_config={"shared_storage_path": "/tmp/ec"},
                )
            ),
        ),
        (
            "speculative_config",
            dict(speculative_config={"method": "ngram", "num_speculative_tokens": 2}),
        ),
        # An explicit backend skips the check of the world size against the
        # GPUs present, so the refusal fires on a single-GPU host.
        (
            "pipeline_parallel_size",
            dict(pipeline_parallel_size=2, distributed_executor_backend="mp"),
        ),
        (
            "data_parallel_size",
            dict(data_parallel_size=2, distributed_executor_backend="mp"),
        ),
        (
            "tensor_parallel_size",
            dict(tensor_parallel_size=2, distributed_executor_backend="mp"),
        ),
        (
            "multi-dimensional rotary positions",
            dict(
                hf_overrides={
                    "architectures": [STUB_ARCH],
                    "rope_parameters": {
                        "rope_type": "default",
                        "mrope_section": [1, 1, 1],
                    },
                }
            ),
        ),
    ],
)
def test_state_model_refuses_unsupported_option(option, kwargs):
    args = {**STATE_ENGINE_KWARGS, **kwargs}
    with pytest.raises(ValueError, match=f"{option}.* is not supported for this model"):
        EngineArgs(**args).create_engine_config()


def _config_with_parallel_fields(arch: str, **fields) -> VllmConfig:
    """A config of `arch` whose parallel config has `fields` set, built from
    config objects so that no other check of those modes runs first."""
    base = EngineArgs(**_engine_kwargs(arch)).create_engine_config()
    parallel_config = ParallelConfig()
    for name, value in fields.items():
        setattr(parallel_config, name, value)
    return VllmConfig(
        model_config=base.model_config,
        cache_config=base.cache_config,
        scheduler_config=base.scheduler_config,
        parallel_config=parallel_config,
    )


@pytest.mark.parametrize("option", ["enable_fault_tolerance", "enable_elastic_ep"])
def test_model_declining_warmup_refuses_modes_that_rerun_it(option):
    with pytest.raises(ValueError, match=f"{option}.* is not supported for this model"):
        _config_with_parallel_fields(NO_WARMUP_ARCH, **{option: True})


def test_state_model_refuses_recompute_on_fault_recovery():
    """Recompute recovery would preempt state its tokens cannot rebuild."""
    with pytest.raises(
        ValueError, match="request_failure_policy.* is not supported for this model"
    ):
        _config_with_parallel_fields(
            STUB_ARCH,
            enable_fault_tolerance=True,
            fault_tolerance_config=FaultToleranceConfig(
                request_failure_policy="recompute"
            ),
        )


def test_state_model_refuses_explicit_chunked_prefill():
    with pytest.raises(
        ValueError, match="enable_chunked_prefill is not supported for this model"
    ):
        EngineArgs(
            **STATE_ENGINE_KWARGS, enable_chunked_prefill=True
        ).create_engine_config()


def _state_group(spec: MambaSpec | None = None):
    layer = MambaManager.layer_config(spec or _state_spec(), recomputable=False)
    return new_kv_cache_group(["state"], layer)


def _attention_group(block_size: int = 64):
    return new_kv_cache_group(
        ["attn"],
        AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        ),
    )


def _verify_groups(
    *groups,
    declared: bool = True,
    max_model_len: int = 64,
    facts: Mapping[str, object] | None = None,
) -> None:
    """The engine's startup check over `groups`, for a model that declares
    `SupportsPersistentState` when `declared`, with `facts` overriding the
    declaration's defaults."""
    model_config = {
        **STATE_FACTS,
        **(facts or {}),
        "has_persistent_state": declared,
        "max_model_len": max_model_len,
    }
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(**model_config))
    kv_cache_config = KVCacheConfig(
        num_blocks=4, kv_cache_tensors=[], kv_cache_groups=list(groups)
    )
    verify_persistent_state_groups(vllm_config, kv_cache_config)


@pytest.mark.parametrize(
    ("groups", "message"),
    [
        (
            lambda: [_state_group(_state_spec(block_size=32))],
            r"State group 0 \(layer state\) has block_size 32, below max_model_len 64",
        ),
        (
            lambda: [_attention_group(16), _state_group(_state_spec(block_size=16))],
            r"State group 1 \(layer state\) has block_size 16, below max_model_len 64",
        ),
    ],
    ids=["state", "hybrid"],
)
def test_state_group_refuses_a_page_shorter_than_max_model_len(groups, message):
    """A request longer than the block size would move its state to a new
    page, so a state page must span `max_model_len`."""
    with pytest.raises(ValueError, match=message):
        _verify_groups(*groups(), max_model_len=64)


def test_state_declaration_and_state_groups_must_agree():
    """A model has a state group if and only if it declares persistent state,
    so every persistent-state check keys on one fact."""
    _verify_groups(_state_group(), declared=True)
    _verify_groups(_attention_group(), _state_group(), declared=True)
    _verify_groups(_attention_group(), declared=False)
    with pytest.raises(ValueError, match="SupportsPersistentState"):
        _verify_groups(_attention_group(), declared=True)
    with pytest.raises(ValueError, match="SupportsPersistentState"):
        _verify_groups(_state_group(), declared=False)


def test_input_driven_model_refuses_a_reconstructible_group():
    """An attention group's KV cache is rebuilt from a token history, which an
    input-driven stream does not keep."""
    _verify_groups(_state_group(), facts=INPUT_DRIVEN_FACTS)
    with pytest.raises(
        ValueError, match=r"persistent_state_stream_mode.* is not supported"
    ):
        _verify_groups(_attention_group(), _state_group(), facts=INPUT_DRIVEN_FACTS)


# AsyncLLM streams


class _CustomLogitsProcessor(LogitsProcessor):
    """Stands for a processor installed under `vllm.logits_processors`."""


def _request_from(*, request_id, prompt, params, resumable=False, **kwargs):
    """What the input processor makes of `prompt`: its tokens, or one token
    for any other content."""
    ids = prompt.get("prompt_token_ids") if isinstance(prompt, Mapping) else None
    embeds = prompt.get("prompt_embeds") if isinstance(prompt, Mapping) else None
    fields = {k: kwargs[k] for k in ("continuation", "external_req_id") if k in kwargs}
    return EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=list(ids or [1]),
        prompt_embeds=embeds,
        mm_features=None,
        sampling_params=params,
        pooling_params=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        resumable=resumable,
        **fields,
    )


def _state_llm(
    monkeypatch: pytest.MonkeyPatch,
    *,
    persistent_state: bool = True,
    max_pending: int = 8,
    logits_processors: list[str] | None = None,
    installed_processors: bool = False,
    stream_mode: str = "turn",
    row_bound: int | None = None,
    input_processor: InputProcessor | None = None,
) -> AsyncLLM:
    """An `AsyncLLM` with its real output processor over a mocked engine core.

    `llm.engine_core.feed` takes the `EngineCoreOutputs`, or an exception to
    raise, that the engine core returns next. `stream_mode` and `row_bound` are
    the model's declarations. `input_processor` replaces the mocked input
    processor, which passes parameters through unprocessed.
    """
    engine_core = MagicMock(client_index=3)
    engine_core.resources.engine_dead = False
    engine_core.resources.stop_requested = False
    engine_core.admit_stream_async = AsyncMock(return_value=None)
    engine_core.add_request_async = AsyncMock()
    engine_core.abort_requests_async = AsyncMock()
    engine_core.get_supported_tasks_async = AsyncMock(return_value=("generate",))
    engine_core.feed = asyncio.Queue()

    async def get_output_async():
        item = await engine_core.feed.get()
        if isinstance(item, BaseException):
            raise item
        return item

    engine_core.get_output_async = get_output_async
    if input_processor is None:
        input_processor = MagicMock()
        input_processor.process_inputs.side_effect = _request_from
        # The real id assignment, which sets `external_req_id` as serving does.
        input_processor.assign_request_id.side_effect = InputProcessor.assign_request_id
        input_processor.process_inputs_async = AsyncMock(
            side_effect=lambda request_id, prompt, params, **kwargs: _request_from(
                request_id=request_id, prompt=prompt, params=params, **kwargs
            )
        )
    renderer = MagicMock(tokenizer=None, mm_processor_cache=None)
    for name, value in (
        ("maybe_register_config_serialize_by_value", MagicMock()),
        ("load_stat_logger_plugin_factories", MagicMock(return_value=[])),
        ("renderer_from_config", MagicMock(return_value=renderer)),
        ("InputProcessor", MagicMock(return_value=input_processor)),
        ("extract_prompt_components", lambda model_config, prompt: ("", None, None)),
    ):
        monkeypatch.setattr(async_llm_module, name, value)
    monkeypatch.setattr(
        async_llm_module.EngineCoreClient,
        "make_async_mp_client",
        MagicMock(return_value=engine_core),
    )
    installed = [
        SimpleNamespace(
            name="custom",
            value=f"{__name__}:_CustomLogitsProcessor",
            group=logits_loader.LOGITSPROCS_GROUP,
            load=lambda: _CustomLogitsProcessor,
        )
    ]
    monkeypatch.setattr(
        logits_loader,
        "entry_points",
        lambda **kwargs: installed if installed_processors else [],
    )

    config = MagicMock()
    config.logging_config = LoggingConfig()
    config.lora_config = None
    config.observability_config.otlp_traces_endpoint = None
    config.profiler_config.should_profile_frontend = False
    config.is_mm_encoder_only = False
    config.cache_config.kv_sharing_fast_prefill = False
    config.parallel_config.enable_fault_tolerance = False
    config.scheduler_config.stream_interval = 1
    config.scheduler_config.max_pending_stream_inputs = max_pending
    config.scheduler_config.max_num_queued_reqs = None
    config.scheduler_config.max_num_queued_tokens = None
    config.model_config.has_persistent_state = persistent_state
    config.model_config.persistent_state_stream_mode = stream_mode
    config.model_config.persistent_state_max_row_output_tokens = row_bound
    config.model_config.is_diffusion = False
    config.model_config.logits_processors = logits_processors
    return AsyncLLM(config, MagicMock(), log_stats=False, log_requests=False)


INPUT_DRIVEN = dict(stream_mode="input_driven", row_bound=ROW_BOUND)
"""The `_state_llm` arguments of an input-driven model."""

STREAM_MODES = {"turn": {}, "input_driven": INPUT_DRIVEN}


def _params(**kwargs) -> SamplingParams:
    return SamplingParams(**{"max_tokens": 4, "output_kind": DELTA, **kwargs})


def _chunks(*prompts, reads: list | None = None, then: Exception | None = None):
    """An input iterator over `prompts` (token lists, prompts or
    `StreamingInput`s) that records each input it yields in `reads` and raises
    `then` after the last."""

    async def chunks():
        for prompt in prompts:
            await asyncio.sleep(0)
            if isinstance(prompt, list):
                prompt = TokensPrompt(prompt_token_ids=list(prompt))
            if not isinstance(prompt, StreamingInput):
                prompt = StreamingInput(prompt=prompt)
            if reads is not None:
                reads.append(prompt)
            yield prompt
        if then is not None:
            raise then

    return chunks()


WATCHDOG = 30.0
"""Seconds before a wait counts as a hang; no test relies on it for timing."""


async def _until(predicate, what: str) -> None:
    """Wait until `predicate()` holds."""

    async def poll():
        while not predicate():
            await asyncio.sleep(0.001)

    try:
        await asyncio.wait_for(poll(), WATCHDOG)
    except TimeoutError:
        pytest.fail(f"timed out waiting for {what}")


async def _let_ready_tasks_run() -> None:
    """Before a check that something did not happen: give every ready task the
    chance to do it."""
    for _ in range(50):
        await asyncio.sleep(0)


async def _open(llm: AsyncLLM, chunks, params: SamplingParams | None = None):
    """Open a stream and return its output collector."""
    return await llm._add_streaming_input_request("ext", chunks, params or _params())


def _sent(llm: AsyncLLM) -> list[EngineCoreRequest]:
    return [call.args[0] for call in llm.engine_core.add_request_async.await_args_list]


def _sent_prompts(llm: AsyncLLM) -> list[list[int] | None]:
    return [request.prompt_token_ids for request in _sent(llm)]


def _stream_id(llm: AsyncLLM) -> str:
    """The internal request id of the stream `llm` opened."""
    admission = llm.engine_core.admit_stream_async.await_args
    return admission.args[0].request_id if admission else _sent(llm)[0].request_id


def _aborted(llm: AsyncLLM) -> list[str]:
    return [
        request_id
        for call in llm.engine_core.abort_requests_async.await_args_list
        for request_id in call.args[0]
    ]


def _emit(
    llm: AsyncLLM,
    request_id: str,
    token_ids: list[int] | None = None,
    finish_reason: FinishReason | None = None,
    terminal: bool = False,
) -> None:
    llm.engine_core.feed.put_nowait(
        EngineCoreOutputs(
            outputs=[
                EngineCoreOutput(
                    request_id=request_id,
                    new_token_ids=token_ids or [],
                    finish_reason=finish_reason,
                    terminal=terminal,
                )
            ]
        )
    )


def _input_end(mode: str) -> FinishReason:
    """The finish reason of the output that ends an input: a turn's last
    output, or an input-driven stream's completion report."""
    return FinishReason.STOP if mode == "turn" else FinishReason.INPUT_COMPLETE


async def _consume(llm: AsyncLLM, chunks, params: SamplingParams | None = None):
    """Run `generate` over `chunks` to its end."""

    async def consume():
        return [out async for out in llm.generate(chunks, params or _params(), "ext")]

    return await asyncio.wait_for(consume(), WATCHDOG)


async def _run_inputs(llm: AsyncLLM, chunks, params: SamplingParams | None = None):
    """Open a stream, wait until its input task has ended, and return its
    output collector."""
    collector = await _open(llm, chunks, params)
    input_task = collector._input_stream_task
    await _until(input_task.done, "the input task to end")
    return collector


@pytest.mark.asyncio
async def test_state_stream_is_admitted_before_its_inputs_are_read(monkeypatch):
    llm = _state_llm(monkeypatch)
    events = []

    async def admit(request, *args, **kwargs):
        events.append("admit")

    llm.engine_core.admit_stream_async.side_effect = admit

    async def chunks():
        events.append("read")
        yield StreamingInput(prompt=TokensPrompt(prompt_token_ids=[1]))

    collector = await _open(llm, chunks())
    await _until(lambda: len(_sent(llm)) == 2, "the input and the close")

    assert events == ["admit", "read"]
    assert _stream_id(llm) == collector.request_id
    assert {request.request_id for request in _sent(llm)} == {collector.request_id}


REFUSED_SAMPLING_PARAMETERS = [
    ("presence_penalty", dict(presence_penalty=0.5)),
    ("frequency_penalty", dict(frequency_penalty=0.5)),
    ("repetition_penalty", dict(repetition_penalty=1.1)),
    ("bad_words", dict(bad_words=["no"])),
    ("prompt_logprobs", dict(prompt_logprobs=1)),
    ("thinking_token_budget", dict(thinking_token_budget=8)),
]
"""Parameters whose effect outlives a turn, each alone."""

STREAMING_INPUT_REFUSALS = [
    ("n", dict(n=2)),
    ("stop", dict(stop=["."])),
    ("output_kind", dict(output_kind=RequestOutputKind.FINAL_ONLY)),
]
"""What input streaming refuses for every model."""

REFUSED_STREAM_PARAMETERS = [
    *REFUSED_SAMPLING_PARAMETERS,
    *STREAMING_INPUT_REFUSALS,
    ("output_kind", dict(output_kind=RequestOutputKind.CUMULATIVE)),
]
"""Every parameter a state stream's input cannot carry."""

LOADED_PROCESSORS = [
    dict(logits_processors=["pkg.module:Processor"]),
    dict(installed_processors=True),
]
"""Custom logits processors from the model config, and from an entry point."""


@pytest.mark.asyncio
@pytest.mark.parametrize(("parameter", "params"), REFUSED_STREAM_PARAMETERS)
async def test_state_stream_refuses_generate_parameter_before_reading_input(
    monkeypatch, parameter, params
):
    llm = _state_llm(monkeypatch)
    reads: list = []

    with pytest.raises(
        VLLMValidationError, match=f"{parameter}.* is not supported for this model"
    ):
        await _consume(llm, _chunks([1], reads=reads), _params(**params))

    assert not reads
    assert not _sent(llm)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "loaded", LOADED_PROCESSORS, ids=["model_config", "entry_point"]
)
async def test_state_stream_refused_while_custom_logits_processors_are_loaded(
    monkeypatch, loaded
):
    llm = _state_llm(monkeypatch, **loaded)
    reads: list = []

    with pytest.raises(VLLMValidationError, match="logits_processors"):
        await _consume(llm, _chunks([1], reads=reads))

    assert not reads
    assert not _sent(llm)


@pytest.mark.asyncio
async def test_input_iterator_is_not_advanced_while_no_credit_is_free(monkeypatch):
    llm = _state_llm(monkeypatch, max_pending=2)
    reads: list = []

    await _open(llm, _chunks(*([i] for i in range(1, 7)), reads=reads))
    await _until(lambda: len(_sent(llm)) >= 2, "two inputs")
    await _let_ready_tasks_run()

    assert len(reads) == 2
    assert _sent_prompts(llm) == [[1], [2]]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", STREAM_MODES)
async def test_credit_returns_once_the_consumer_receives_the_turn_end(
    monkeypatch, mode
):
    """Even a turn end or a completion report that carries no text releases
    its input's credit."""
    llm = _state_llm(monkeypatch, max_pending=2, **STREAM_MODES[mode])
    reads: list = []
    collector = await _open(llm, _chunks([1], [2], [3], [4], reads=reads))
    await _until(lambda: len(_sent(llm)) >= 2, "two inputs")

    _emit(llm, _stream_id(llm), [], _input_end(mode))
    await _until(collector.ready.is_set, "the turn end to reach the collector")
    await _let_ready_tasks_run()
    assert len(reads) == 2

    boundary = collector.get_nowait()
    await _until(lambda: len(_sent(llm)) >= 3, "the third input")
    await _let_ready_tasks_run()

    assert boundary is not None and not boundary.finished
    assert boundary.outputs[0].finish_reason == "stop"
    assert len(reads) == 3
    assert _sent_prompts(llm) == [[1], [2], [3]]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", STREAM_MODES)
async def test_stream_closes_and_ends_with_its_only_credit_held(monkeypatch, mode):
    """The close and the terminal output take no credit."""
    llm = _state_llm(monkeypatch, max_pending=1, **STREAM_MODES[mode])
    consumer = asyncio.ensure_future(_consume(llm, _chunks([1])))
    await _until(lambda: _sent(llm), "the input")
    await _let_ready_tasks_run()
    assert [r.resumable for r in _sent(llm)] == [True]

    _emit(llm, _stream_id(llm), [5], _input_end(mode))
    await _until(lambda: len(_sent(llm)) == 2, "the close")
    assert [r.resumable for r in _sent(llm)] == [True, False]

    _emit(llm, _stream_id(llm), [], FinishReason.STOP, terminal=True)
    outputs = await asyncio.wait_for(consumer, WATCHDOG)

    assert [output.finished for output in outputs] == [False, True]
    await _let_ready_tasks_run()
    assert [r.resumable for r in _sent(llm)] == [True, False]


# AsyncLLM policy of input-driven streams


INPUT_DRIVEN_REFUSALS = [
    (
        "structured_outputs",
        dict(structured_outputs=StructuredOutputsParams(regex="a+")),
    ),
    ("min_tokens", dict(min_tokens=1)),
    (
        "repetition_detection",
        dict(
            repetition_detection=RepetitionDetectionParams(
                max_pattern_size=1, min_count=2
            )
        ),
    ),
    ("trace_decode_token_ids", dict(trace_decode_token_ids=[1])),
    ("logprobs", dict(logprobs=0)),
    ("logprob_token_ids", dict(logprob_token_ids=[1])),
    ("prompt_logprobs", dict(prompt_logprobs=1)),
    ("prompt_logprob_token_ids", dict(prompt_logprob_token_ids=[[1]])),
]
"""Parameters no request of an input-driven model takes, each alone."""

LORA = LoRARequest(lora_name="adapter", lora_int_id=1, lora_path="/adapter")


def _assert_closed_after(llm: AsyncLLM, prompts: list[list[int]]) -> None:
    """The stream's input task sent `prompts` and then the close, and aborted
    nothing."""
    assert _sent_prompts(llm)[:-1] == prompts
    assert [r.resumable for r in _sent(llm)] == [True] * len(prompts) + [False]
    assert not _aborted(llm)


async def _input_error_at_close(llm: AsyncLLM, collector) -> Exception:
    """Publish the terminal output that the close of `llm`'s stream produces,
    and return what the collector raises in its place."""
    _emit(llm, _stream_id(llm), [], FinishReason.STOP, terminal=True)
    with pytest.raises(async_llm_module.InputStreamError) as raised:
        await asyncio.wait_for(collector.get(), WATCHDOG)
    return raised.value.cause


@pytest.mark.asyncio
@pytest.mark.parametrize("position", ["first", "update"])
@pytest.mark.parametrize(("parameter", "params"), INPUT_DRIVEN_REFUSALS)
async def test_input_driven_input_carrying_a_refused_parameter_ends_the_stream(
    monkeypatch, parameter, params, position
):
    """After the inputs sent before it, in place of the close's terminal
    output."""
    llm = _state_llm(monkeypatch, **INPUT_DRIVEN)
    refused = StreamingInput(
        prompt=TokensPrompt(prompt_token_ids=[2]), sampling_params=_params(**params)
    )
    inputs = [refused, [3]] if position == "first" else [[1], refused, [3]]

    collector = await _run_inputs(llm, _chunks(*inputs))

    _assert_closed_after(llm, [] if position == "first" else [[1]])
    error = await _input_error_at_close(llm, collector)
    assert isinstance(error, VLLMValidationError)
    assert error.parameter == parameter
    assert re.search(f"{parameter} is not supported for this model", str(error))


# Scheduler-side admission


def _state_scheduler(
    monkeypatch: pytest.MonkeyPatch,
    facts: Mapping[str, object] | None = None,
    **kwargs,
):
    """A state model's scheduler, `facts` overriding the declaration's
    defaults (`STATE_FACTS`)."""
    declare_state_facts(monkeypatch, **(facts or {}))
    layer_config = MambaManager.layer_config(_state_spec(), recomputable=False)
    # The stub state model does not declare chunked prefill.
    kwargs.setdefault("enable_chunked_prefill", False)
    return create_scheduler(
        max_model_len=64, block_size=64, kv_cache_layer_config=layer_config, **kwargs
    )


def _stream_request(request_id: str, num_tokens: int = 3, **kwargs):
    continuation = kwargs.pop("continuation", False)
    resumable = kwargs.pop("resumable", True)
    kwargs.setdefault(
        "sampling_params",
        SamplingParams(max_tokens=kwargs.pop("max_tokens", 16), output_kind=DELTA),
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=num_tokens,
        req_ids=[request_id],
        block_size=64,
        **kwargs,
    )
    request.resumable = resumable
    request.continuation = continuation
    request.client_index = 1
    return request


def _step(scheduler, req_ids: list[str], sampled: list[list[int]]):
    output = scheduler.schedule()
    return scheduler.update_from_output(
        output, ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled)
    )


def _park(scheduler, request_id: str):
    request = _stream_request(request_id)
    scheduler.add_request(request)
    _step(scheduler, [request_id], [[EOS_TOKEN_ID]])
    assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    return request


# Engine core


def _bare_core(scheduler, facts: Mapping[str, object] | None = None) -> EngineCoreProc:
    """A bare engine core over `scheduler` whose executor is a mock and which
    publishes into a `_PublishLog`. Its model config declares the state facts
    (`STATE_FACTS`, `facts` overriding them), as `ModelConfig` does for the
    scheduler of `_state_scheduler`."""
    core = object.__new__(EngineCoreProc)
    core._checkpoint_state = CheckpointState.RUNNING
    core._checkpoint_error = None
    core._kv_cache_reclaimable = False
    core.vllm_config = MagicMock()
    for name, value in {**STATE_FACTS, **(facts or {})}.items():
        setattr(core.vllm_config.model_config, name, value)
    core.vllm_config.watermark_config = None
    core.vllm_config.aux_output_config = AuxOutputConfig()
    core.prefix_hash_config = None
    core.request_block_hasher = None
    core.mm_receiver_cache = None
    core.model_executor = MagicMock()
    core.model_executor.is_sleeping = False
    core.model_executor.vllm_config.cache_config.enable_extensible_kv_cache = False
    core.scheduler = scheduler
    core.batch_queue = None
    core.engines_running = False
    core.has_coordinator = False
    core.reject_new_requests = False
    core.shutdown_state = EngineShutdownState.RUNNING
    core._idle_state_callbacks = []
    core.output_queue = _PublishLog(core)
    core.input_queue = queue.Queue()
    core.aborts_queue = queue.Queue()
    core._deferred_inputs = deque()
    core.process_input_queue_block = False
    return core


def _core_request(request_id: str, prompt_token_ids: list[int], **kwargs):
    return EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=4, output_kind=DELTA),
        pooling_params=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        **kwargs,
    )


def _free_pages(scheduler) -> int:
    return scheduler.kv_cache_manager.block_pool.get_num_free_blocks()


class _PublishLog(queue.Queue):
    """An output queue that records each output it receives with whether the
    scheduler still held its request, and the free page count, at that moment."""

    def __init__(self, core: EngineCoreProc) -> None:
        super().__init__()
        self.core = core
        self.published: list[tuple[int, EngineCoreOutput, bool, int]] = []

    def put_nowait(self, item) -> None:
        client_index, outputs = item
        scheduler = self.core.scheduler
        for output in outputs.outputs:
            self.published.append(
                (
                    client_index,
                    output,
                    scheduler.has_request(output.request_id),
                    _free_pages(scheduler),
                )
            )
        super().put_nowait(item)


def _live_core(
    monkeypatch: pytest.MonkeyPatch,
    ordinary: bool = False,
    facts: Mapping[str, object] | None = None,
    **scheduler_kwargs,
):
    """A bare engine core over a real scheduler, a state model's unless
    `ordinary`, and the scheduler's free page count before any request.
    `facts` override the state model's declaration for the scheduler and
    the engine core alike."""
    if ordinary:
        scheduler = create_scheduler(
            max_model_len=64, block_size=64, **scheduler_kwargs
        )
        facts = {"has_persistent_state": False}
    else:
        scheduler = _state_scheduler(monkeypatch, facts, **scheduler_kwargs)
    return _bare_core(scheduler, facts), _free_pages(scheduler)


def _add(core: EngineCoreProc, request) -> None:
    request.client_index = 1
    core._handle_client_request(EngineCoreRequestType.ADD, (request, 0))


def _close(request_id: str = "s"):
    return _stream_request(request_id, 1, resumable=False, continuation=True)


def _update(request_id: str = "s", num_tokens: int = 1):
    return _stream_request(request_id, num_tokens, continuation=True)


def _hold(core: EngineCoreProc, kind: str):
    if kind == "admitted":
        request = _stream_request("s", 0)
        assert core.scheduler.admit_stream(request) is None
        return request
    return _park(core.scheduler, "s")


@pytest.mark.parametrize("kind", ["parked", "admitted"])
def test_close_of_a_parked_stream_publishes_its_end_after_freeing_it(monkeypatch, kind):
    core, free_pages = _live_core(monkeypatch)
    request = _hold(core, kind)

    _add(core, _close())

    [(client_index, output, held, free_at_publish)] = core.output_queue.published
    assert request.status == RequestStatus.FINISHED_STOPPED
    assert (client_index, output.finish_reason, output.terminal) == (
        1,
        FinishReason.STOP,
        True,
    )
    assert not held
    assert free_at_publish == free_pages


def _drain_inputs(core: EngineCoreProc) -> None:
    """Handle every queued input, as the busy loop does before a step."""
    core.has_work = lambda: True
    core._process_input_queue()
    del core.has_work


def _admission() -> EngineCoreRequest:
    return _core_request("s", [], resumable=True, client_index=1)


def _hold_single_request(core: EngineCoreProc) -> None:
    request = _stream_request("held-1", resumable=False)
    core.scheduler.add_request(request)
    core.scheduler.schedule()


def _admit_full(core: EngineCoreProc) -> None:
    assert core.scheduler.admit_stream(_stream_request("held-1", 0)) is None


def _admit_paused(core: EngineCoreProc) -> None:
    core.pause_scheduler(mode="keep", clear_cache=False)


def _admit_draining_pause(core: EngineCoreProc) -> None:
    _hold_single_request(core)
    future = core.pause_scheduler(mode="wait", clear_cache=True)
    assert future is not None and not future.done()


def _admit_draining_sleep(core: EngineCoreProc) -> None:
    _hold_single_request(core)
    future = core.sleep(level=1, mode="wait")
    assert future is not None and not future.done()


@pytest.mark.parametrize(
    ("prepare", "reason"),
    [
        (None, None),
        (_admit_full, "active_limit"),
        (_admit_paused, "engine_paused"),
        (_admit_draining_pause, "engine_paused"),
        (_admit_draining_sleep, "engine_paused"),
    ],
    ids=["admitted", "active_limit", "paused", "draining_pause", "draining_sleep"],
)
def test_admit_stream_admits_or_returns_the_refusal_reason(
    monkeypatch, prepare, reason
):
    """A refusal creates no request and publishes nothing; a wait-mode pause or
    sleep that clears the cache refuses while it drains a single request."""
    core, _ = _live_core(monkeypatch, max_num_seqs=1)
    if prepare is not None:
        prepare(core)

    assert core.admit_stream(_admission()) == reason

    assert core.scheduler.has_request("s") is (reason is None)
    assert core.output_queue.published == []


@pytest.mark.asyncio
async def test_generate_raises_the_shutdown_refusal_of_a_new_stream(monkeypatch):
    """A draining core refuses the admission call itself, and the caller gets
    the same typed, retryable error as for the other admission refusals."""
    core, _ = _live_core(monkeypatch)
    core.shutdown_state = EngineShutdownState.SHUTTING_DOWN
    llm = _state_llm(monkeypatch)

    async def admit(request):
        future = asyncio.get_running_loop().create_future()
        core._handle_client_request(
            EngineCoreRequestType.UTILITY, (1, 0, "admit_stream", (request,))
        )
        _, outputs = core.output_queue.get_nowait()
        _process_utility_output(outputs.utility_output, {0: future})
        return await future

    llm.engine_core.admit_stream_async.side_effect = admit

    async def chunks():
        yield StreamingInput(prompt=TokensPrompt(prompt_token_ids=[1]))

    with pytest.raises(StreamAdmissionError) as excinfo:
        await _consume(llm, chunks())

    assert excinfo.value.reason == "engine_shutting_down"
    assert not core.scheduler.requests
    assert not llm.output_processor.has_unfinished_requests()


def test_admit_stream_is_refused_for_an_ordinary_model():
    core = _bare_core(create_scheduler())

    with pytest.raises(ValueError, match="admit_stream is not supported"):
        core.admit_stream(_admission())


# Engine-core guards that hold for every client


def _only_output(core: EngineCoreProc):
    [published] = cast(_PublishLog, core.output_queue).published
    return published


def _assert_ended_after_free(core, free_pages, finish_reason, code=None):
    client_index, output, held, free_at_publish = _only_output(core)
    assert (client_index, output.finish_reason, output.terminal) == (
        1,
        finish_reason,
        True,
    )
    assert not held
    assert free_at_publish == free_pages
    if code is not None:
        assert output.error is not None and output.error.code == code
    return output


def _hold_kind(core: EngineCoreProc, kind: str):
    """Hold the state stream `s`: admitted with no input, waiting with its
    first input, or parked after a turn."""
    if kind == "waiting":
        request = _stream_request("s")
        core.scheduler.add_request(request)
        return request
    return _hold(core, kind)


HOLD_KINDS = ["admitted", "waiting", "parked"]


def _abort_from_input_queue(core: EngineCoreProc) -> None:
    core._handle_client_request(EngineCoreRequestType.ABORT, ["s"])


def _abort_from_eager_queue(core: EngineCoreProc) -> None:
    core.aborts_queue.put_nowait(["s"])
    core._process_aborts_queue()


@pytest.mark.parametrize("kind", HOLD_KINDS)
@pytest.mark.parametrize(
    "abort",
    [_abort_from_input_queue, _abort_from_eager_queue],
    ids=["input_queue", "eager_queue"],
)
def test_explicit_abort_publishes_the_stream_end_after_freeing_it(
    monkeypatch, kind, abort
):
    core, free_pages = _live_core(monkeypatch)
    request = _hold_kind(core, kind)

    abort(core)
    abort(core)

    assert request.status == RequestStatus.FINISHED_ABORTED
    _assert_ended_after_free(core, free_pages, FinishReason.ABORT)


def _structured_params(backend: str | None = None) -> SamplingParams:
    """Parameters whose structured outputs are built anew on each call; a
    `backend` is recorded as validation records it."""
    structured_outputs = StructuredOutputsParams(regex="a+")
    structured_outputs._backend = backend
    return SamplingParams(
        max_tokens=4, output_kind=DELTA, structured_outputs=structured_outputs
    )


def _no_tokens(request_id: str = "s", continuation: bool = False):
    return _stream_request(request_id, 0, continuation=continuation)


def _features_without_tokens(request_id: str = "s", continuation: bool = False):
    request = _no_tokens(request_id, continuation)
    request.mm_features = [_feature(offset=0, length=2)]
    return request


def _with_embeddings(request_id: str = "s", continuation: bool = False):
    request = _stream_request(request_id, 2, continuation=continuation)
    request.prompt_embeds = torch.zeros(2, 4)
    return request


def _with_structured_outputs(
    request_id: str = "s", continuation: bool = False, backend: str | None = None
):
    request = _stream_request(
        request_id,
        2,
        continuation=continuation,
        sampling_params=_structured_params(backend),
    )
    assert request.use_structured_output
    return request


def _feature(offset: int, length: int) -> MultiModalFeatureSpec:
    return MultiModalFeatureSpec(
        data=None,
        modality="audio",
        identifier=f"audio-{offset}",
        mm_position=PlaceholderRange(offset=offset, length=length),
    )


INAPPLICABLE = {
    "no_tokens": _no_tokens,
    "features_without_tokens": _features_without_tokens,
    "embeddings": _with_embeddings,
}


@pytest.mark.parametrize("kind", HOLD_KINDS)
@pytest.mark.parametrize("make", INAPPLICABLE.values(), ids=INAPPLICABLE.keys())
def test_inapplicable_continuation_ends_its_stream_with_a_validation_error(
    monkeypatch, kind, make
):
    core, free_pages = _live_core(monkeypatch)
    request = _hold_kind(core, kind)

    _add(core, make(continuation=True))

    assert request.status == RequestStatus.FINISHED_ERROR
    _assert_ended_after_free(core, free_pages, FinishReason.ERROR, "validation_error")


@pytest.mark.parametrize("make", INAPPLICABLE.values(), ids=INAPPLICABLE.keys())
def test_inapplicable_opener_creates_no_request(monkeypatch, make):
    core, free_pages = _live_core(monkeypatch)

    _add(core, make())

    assert not core.scheduler.has_request("s")
    _assert_ended_after_free(core, free_pages, FinishReason.ERROR, "validation_error")


@pytest.mark.parametrize("case", ["same", "backend_differs", "changed"])
def test_continuation_must_keep_the_streams_structured_outputs(monkeypatch, case):
    core, free_pages = _live_core(monkeypatch)
    request = _with_structured_outputs(backend="xgrammar")
    core.scheduler.add_request(request)

    if case == "changed":
        _add(core, _update("s", 2))
        assert request.status == RequestStatus.FINISHED_ERROR
        _assert_ended_after_free(
            core, free_pages, FinishReason.ERROR, "validation_error"
        )
    else:
        # An equal constraint built apart from the stream's; validation records
        # its backend in place, so that can differ.
        backend = "xgrammar" if case == "same" else None
        _add(core, _with_structured_outputs(continuation=True, backend=backend))
        assert core.output_queue.published == []
        assert core.scheduler.has_request("s")


@pytest.mark.parametrize("kind", [*HOLD_KINDS, "single_request"])
def test_opener_for_a_held_id_ends_the_held_request(monkeypatch, kind):
    core, free_pages = _live_core(monkeypatch)
    if kind == "single_request":
        held = _stream_request("s", resumable=False)
        core.scheduler.add_request(held)
    else:
        held = _hold_kind(core, kind)

    _add(core, _stream_request("s", 2))

    assert held.status == RequestStatus.FINISHED_ERROR
    assert not core.scheduler.has_request("s")
    _assert_ended_after_free(core, free_pages, FinishReason.ERROR)


def test_unadmitted_opener_is_admitted_and_runs_its_input(monkeypatch):
    core, _ = _live_core(monkeypatch)
    opener = _stream_request("s", 3)

    _add(core, opener)

    held = core.scheduler.requests["s"]
    assert held.status == RequestStatus.WAITING
    assert held in core.scheduler.resumed_streaming_sessions
    assert len(held.prompt_token_ids) == 3
    assert (held.num_computed_tokens, held.position_offset) == (0, 0)
    assert core.output_queue.published == []
    assert "s" in core.scheduler.schedule().num_scheduled_tokens


def test_second_unadmitted_opener_beyond_the_active_limit_is_refused(monkeypatch):
    """The first opener reserves its row on arrival, so a second one that
    arrives before any step is refused."""
    core, _ = _live_core(monkeypatch, max_num_seqs=1)

    _add(core, _stream_request("a", 3))
    _add(core, _stream_request("b", 3))

    assert core.scheduler.has_request("a")
    assert not core.scheduler.has_request("b")
    client_index, output, held, _ = _only_output(core)
    assert (output.request_id, output.finish_reason, output.terminal) == (
        "b",
        FinishReason.ERROR,
        True,
    )
    assert (output.error.code, output.error.retryable) == ("active_limit", True)
    assert not held


@pytest.mark.parametrize(
    ("held_kind", "make_input", "code"),
    [
        (None, lambda: _stream_request("s", 3), "engine_shutting_down"),
        ("parked", lambda: _stream_request("s", 3), None),
        ("parked", lambda: _no_tokens(continuation=True), "validation_error"),
    ],
    ids=["opener", "opener_for_held_id", "inapplicable_continuation"],
)
def test_shutdown_ends_new_streams_and_broken_inputs_with_one_terminal_output(
    monkeypatch, held_kind, make_input, code
):
    core, free_pages = _live_core(monkeypatch)
    if held_kind is not None:
        _hold_kind(core, held_kind)
    core.shutdown_state = EngineShutdownState.REQUESTED

    _add(core, make_input())

    assert not core.scheduler.has_request("s")
    output = _assert_ended_after_free(core, free_pages, FinishReason.ERROR, code)
    assert (output.error is None) is (code is None)


def test_shutdown_keeps_a_held_stream_draining(monkeypatch):
    core, _ = _live_core(monkeypatch)
    _hold_kind(core, "parked")
    core.shutdown_state = EngineShutdownState.REQUESTED

    _add(core, _update())

    assert core.scheduler.holds_stream("s")
    assert core.output_queue.published == []


def test_shutdown_deadline_ends_a_held_stream(monkeypatch):
    core, free_pages = _live_core(monkeypatch)
    _hold_kind(core, "parked")
    core.vllm_config.shutdown_timeout = 0
    core._shutdown_deadline = float("inf")
    core.shutdown_state = EngineShutdownState.REQUESTED

    core._handle_shutdown()

    assert not core.scheduler.has_request("s")
    _assert_ended_after_free(
        core, free_pages, FinishReason.ERROR, "engine_shutting_down"
    )


@pytest.mark.parametrize("make_input", [_update, _close], ids=["input", "close"])
@pytest.mark.parametrize("held", [None, "single_request"])
def test_shutdown_still_drops_continuations_core_does_not_hold_as_streams(
    monkeypatch, make_input, held
):
    core, _ = _live_core(monkeypatch)
    if held is not None:
        core.scheduler.add_request(_stream_request("s", resumable=False))
    core.shutdown_state = EngineShutdownState.REQUESTED

    _add(core, make_input())

    assert core.scheduler.has_request("s") is (held is not None)
    assert core.output_queue.published == []


def _paused_and_full(core: EngineCoreProc) -> None:
    _admit_full(core)
    _admit_paused(core)
    core.reject_new_requests = True


def test_held_id_outranks_an_inapplicable_input_pause_and_capacity(monkeypatch):
    core, free_pages = _live_core(monkeypatch, max_num_seqs=2)
    held = _hold_kind(core, "parked")
    _paused_and_full(core)

    _add(core, _no_tokens())

    assert held.status == RequestStatus.FINISHED_ERROR
    client_index, output, still_held, _ = _only_output(core)
    assert (output.request_id, output.finish_reason, output.terminal) == (
        "s",
        FinishReason.ERROR,
        True,
    )
    assert output.error is None
    assert not still_held


def _structured_core_request(continuation: bool = False) -> EngineCoreRequest:
    request = _core_request("s", [3, 4], resumable=True, client_index=1)
    request.sampling_params = _structured_params()
    request.continuation = continuation
    return request


def _spy_on_grammar_init(core: EngineCoreProc) -> MagicMock:
    core.structured_output_manager = MagicMock()
    return core.structured_output_manager.grammar_init


@pytest.mark.parametrize("continuation", [False, True], ids=["opener", "continuation"])
def test_only_an_opener_compiles_a_grammar_in_preprocessing(monkeypatch, continuation):
    core, _ = _live_core(monkeypatch)
    grammar_init = _spy_on_grammar_init(core)

    req, _ = core.preprocess_add_request(_structured_core_request(continuation))

    assert req.use_structured_output
    if continuation:
        grammar_init.assert_not_called()
    else:
        grammar_init.assert_called_once_with(req)


@pytest.mark.parametrize("state", [True, False], ids=["state", "ordinary"])
def test_in_process_client_refuses_state_streams_only(state):
    client = object.__new__(InprocClient)
    preprocessed: list[str] = []

    def preprocess_add_request(request):
        preprocessed.append(request.request_id)
        return request, 0

    client.engine_core = SimpleNamespace(
        scheduler=SimpleNamespace(has_unrecomputable_state=state),
        preprocess_add_request=preprocess_add_request,
        add_request=lambda request, wave: None,
    )

    stream = _core_request("s", [1], resumable=True)
    if state:
        with pytest.raises(ValueError, match="not supported for this model"):
            client.add_request(stream)
        client.add_request(_core_request("single", [1]))
        assert preprocessed == ["single"]
    else:
        client.add_request(stream)
        assert preprocessed == ["s"]


@pytest.mark.parametrize("continuation", [True, False], ids=["continuation", "opener"])
def test_cache_miss_on_a_state_stream_input_ends_it_terminally(
    monkeypatch, continuation
):
    """A stream's state cannot replay the input, so even a retryable miss ends
    the stream, and the output still names the hashes the frontend drops."""
    core, free_pages = _live_core(monkeypatch)
    if continuation:
        _park(core.scheduler, "s")
    missed = _core_request(
        "s", [1], resumable=True, continuation=continuation, client_index=1
    )

    core._handle_mm_cache_miss(missed, MultiModalCacheMissError(["h1", "h2"]))
    _drain_inputs(core)

    output = _assert_ended_after_free(
        core, free_pages, FinishReason.ERROR, "multimodal_cache_miss"
    )
    assert output.error.retryable
    assert output.mm_cache_miss_hashes == ["h1", "h2"]
    assert not core.scheduler.has_request("s")
