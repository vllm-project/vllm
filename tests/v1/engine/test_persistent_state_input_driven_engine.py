# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent state at the engine core for an input-driven model: admission
refusals, stream-ending inputs at the ADD, ends with rows in flight, and plain
requests through the engine-core process, the in-process client, the input
processor and `LLM`.

The engine-core tests run a bare `EngineCoreProc` over a real scheduler of a
model that declares the input-driven mode, and step the scheduler directly;
the input processor is the input-driven stub's own, and `LLM` runs the stub
on CUDA, or on any platform over a stand-in engine-core client that runs no
model. The turn-mode rules are in `test_persistent_state_engine.py`.
"""

import gc
import os
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import cast

import pytest
import regex as re
import torch

import vllm.v1.worker.gpu.sample.logits_processor.loader as logits_loader
from tests.utils import create_new_process_for_each_test
from tests.v1.core.test_persistent_state_scheduler import (
    INPUT_DRIVEN_FACTS,
    REPEATS,
    STATE_FACTS,
    TOKEN,
    make_scheduler,
)
from tests.v1.engine.test_persistent_state_engine import (
    INPUT_DRIVEN_ARCH,
    _admission,
    _bare_core,
    _core_request,
    _CustomLogitsProcessor,
    _engine_kwargs,
    _free_pages,
    _params,
    _spy_on_grammar_init,
    _stream_request,
    input_driven_input_processor_of_stub,
    load_stub_models,
)
from vllm import LLM, SamplingParams
from vllm.config import VllmConfig
from vllm.config.ec_manager_config import EncoderCacheManagerConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.exceptions import VLLMValidationError
from vllm.inputs import TokensPrompt
from vllm.lora.request import LoRARequest
from vllm.outputs import RequestError
from vllm.sampling_params import RequestOutputKind, StructuredOutputsParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequest,
    FinishReason,
)
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.request import Request

ADAPTER = LoRARequest("adapter", 1, "/adapter")

REFUSED_FIELDS = [
    ("structured_outputs", dict(structured_outputs=StructuredOutputsParams(regex="a"))),
    ("min_tokens", dict(min_tokens=1)),
    ("repetition_detection", dict(repetition_detection=REPEATS)),
    ("trace_decode_token_ids", dict(trace_decode_token_ids=[1])),
    ("logprobs", dict(logprobs=0)),
    ("logprob_token_ids", dict(logprob_token_ids=[1])),
    ("prompt_logprobs", dict(prompt_logprobs=0)),
    ("prompt_logprob_token_ids", dict(prompt_logprob_token_ids=[[1]])),
]
"""Fields every request of the mode is refused."""

HISTORY_READERS = [
    ("presence_penalty", dict(presence_penalty=0.5)),
    ("frequency_penalty", dict(frequency_penalty=0.5)),
    ("repetition_penalty", dict(repetition_penalty=1.1)),
    ("bad_words", dict(bad_words=["no"])),
    ("thinking_token_budget", dict(thinking_token_budget=8)),
]
"""Stream fields whose effect reads the output history."""

STREAM_REFUSALS = [
    *REFUSED_FIELDS,
    *HISTORY_READERS,
    ("lora_request", dict(lora_request=ADAPTER)),
]
"""What core refuses in a stream's admission and on each of its inputs."""

STREAM_REFUSAL_IDS = [field for field, _ in STREAM_REFUSALS]


PROCESSOR_SOURCES = ["model_config", "entry_point"]


def _core(monkeypatch: pytest.MonkeyPatch, **scheduler_kwargs):
    """A bare engine core over a real scheduler of an input-driven model, and
    the scheduler's free page count before any request.

    The core's own config describes the model as `ModelConfig` does for the
    scheduler, with no custom logits processor loaded from either source.
    """
    scheduler = make_scheduler(
        monkeypatch, facts=INPUT_DRIVEN_FACTS, **scheduler_kwargs
    )
    core = _bare_core(scheduler)
    model_config = core.vllm_config.model_config
    for name, value in {**STATE_FACTS, **INPUT_DRIVEN_FACTS}.items():
        setattr(model_config, name, value)
    model_config.logits_processors = None
    monkeypatch.setattr(logits_loader, "entry_points", lambda **kwargs: [])
    return core, _free_pages(scheduler)


def _load_processors(
    monkeypatch: pytest.MonkeyPatch, core: EngineCoreProc, source: str
) -> None:
    """Load a custom logits processor from the model config or an entry
    point, as `AsyncLLM` reads them."""
    if source == "model_config":
        scheduler = cast(Scheduler, core.scheduler)
        for config in (core.vllm_config, scheduler.vllm_config):
            config.model_config.logits_processors = ["pkg.module:Processor"]
        return
    installed = SimpleNamespace(
        name="custom",
        value=f"{_CustomLogitsProcessor.__module__}:_CustomLogitsProcessor",
        group=logits_loader.LOGITSPROCS_GROUP,
        load=lambda: _CustomLogitsProcessor,
    )
    monkeypatch.setattr(logits_loader, "entry_points", lambda **kwargs: [installed])


def _input(
    request_id: str = "s",
    num_tokens: int = 2,
    *,
    continuation: bool = True,
    resumable: bool = True,
    lora_request: LoRARequest | None = None,
    **fields,
) -> Request:
    """An input of the stream `request_id`, or with `resumable` false a plain
    request, whose sampling parameters set `fields`."""
    request = _stream_request(
        request_id,
        num_tokens,
        continuation=continuation,
        resumable=resumable,
        sampling_params=_params(**fields),
    )
    request.lora_request = lora_request
    return request


def _carrying(
    request: EngineCoreRequest, lora_request: LoRARequest | None = None, **fields
) -> EngineCoreRequest:
    """`request` with sampling parameters that set `fields`."""
    request.sampling_params = _params(**fields)
    request.lora_request = lora_request
    return request


def _admission_carrying(**carried) -> EngineCoreRequest:
    """An `admit_stream` request for `s` that carries `carried`."""
    return _carrying(_admission(), **carried)


def _assert_names_the_field(message: str, field: str) -> None:
    assert re.search(f"{field}.* is not supported for this model", message)


# Admission


@pytest.mark.parametrize(("field", "carried"), STREAM_REFUSALS, ids=STREAM_REFUSAL_IDS)
def test_admit_stream_refuses_a_refused_field_or_adapter(monkeypatch, field, carried):
    """A refusal creates no request, publishes nothing and compiles no
    grammar."""
    core, _ = _core(monkeypatch)
    grammar_init = _spy_on_grammar_init(core)

    assert core.admit_stream(_admission_carrying(**carried)) == "validation_error"

    assert not core.scheduler.has_request("s")
    assert core.output_queue.published == []
    grammar_init.assert_not_called()


@pytest.mark.parametrize("source", PROCESSOR_SOURCES)
def test_admit_stream_refuses_while_custom_logits_processors_are_loaded(
    monkeypatch, source
):
    core, _ = _core(monkeypatch)
    _load_processors(monkeypatch, core, source)

    assert core.admit_stream(_admission()) == "validation_error"

    assert not core.scheduler.has_request("s")
    assert core.output_queue.published == []


# Stream-ending inputs


# Ends at the ADD boundary


# Ends with rows in flight


# Plain requests


@pytest.mark.parametrize(
    ("carried", "field"),
    [
        *[pytest.param(carried, field, id=field) for field, carried in REFUSED_FIELDS],
        pytest.param(dict(lora_request=ADAPTER), "lora_request", id="lora_request"),
    ],
)
def test_input_processor_refuses_a_field_naming_its_parameter(carried, field):
    """`process_inputs` runs for every request and input that `AsyncLLM` or
    `LLMEngine` adds, so `LLM.generate` raises under every engine-core
    client; the field's refusal comes before the existing checks of it,
    such as LoRA support or trace replay being enabled."""
    processor = input_driven_input_processor_of_stub()
    lora_request = carried.pop("lora_request", None)

    with pytest.raises(VLLMValidationError) as raised:
        processor.process_inputs(
            "plain",
            TokensPrompt(prompt_token_ids=[1, 2]),
            _params(**carried),
            supported_tasks=("generate",),
            lora_request=lora_request,
        )

    assert raised.value.parameter == field
    _assert_names_the_field(str(raised.value), field)


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


@contextmanager
def _stub_llm(multiprocessing: bool) -> Iterator[LLM]:
    """An `LLM` of the input-driven stub, with its engine core in another
    process or, through `InprocClient`, in this one."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1" if multiprocessing else "0"
    load_stub_models()
    # The null block plus one 16-byte state page per running request.
    llm = LLM(**_engine_kwargs(INPUT_DRIVEN_ARCH), num_gpu_blocks_override=3)
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()
        del llm
        gc.collect()


def _generates(llm: LLM) -> bool:
    """Whether a plain request still completes through `llm`."""
    [output] = llm.generate(
        [TokensPrompt(prompt_token_ids=[1, 2])], SamplingParams(max_tokens=2)
    )
    return output.finished


@requires_cuda
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("multiprocessing", [True, False])
def test_llm_raises_core_refusal_and_drops_the_rest_of_the_call(multiprocessing):
    """Requests built without `process_inputs` reach core, which refuses them
    at their ADDs: the engine-core process publishes each refusal as its own
    message, and `LLMEngine.step` raises the first, while `InprocClient`
    raises at the first add. Either way the call's other requests, the second
    refused request and a request with `n=2` with its parent, are dropped,
    and the next call runs, ignoring the second refusal."""
    with _stub_llm(multiprocessing) as llm:
        engine = llm.llm_engine

        with pytest.raises(VLLMValidationError) as raised:
            # Core publishes each refusal at its ADD, before the step that
            # runs the request queued behind them.
            for request_id in ("refused", "also_refused"):
                refused = _core_request(request_id, [1, 2])
                refused.sampling_params = SamplingParams(
                    max_tokens=2, logprobs=0, output_kind=RequestOutputKind.FINAL_ONLY
                )
                engine.add_request(refused.request_id, refused, refused.sampling_params)
            llm.enqueue([TokensPrompt(prompt_token_ids=[3, 4])], SamplingParams(n=2))
            llm.wait_for_completion()

        _assert_names_the_field(str(raised.value), "logprobs")
        assert not engine.has_unfinished_requests()
        assert not engine.output_processor.request_states
        assert not engine.output_processor.parent_requests
        assert not engine.output_processor.external_req_ids
        assert _generates(llm)


STEP_BUDGET = 8
"""The token budget of one step of `_ProcessClient`'s engine core."""


class _ProcessClient:
    """An engine-core client that delivers core's outputs as the engine-core
    process does: core refuses at its ADD a prompt longer than `STEP_BUDGET`
    tokens and publishes each refusal as its own message,
    and each other request finishes at the next step with `max_tokens`
    tokens."""

    def __init__(self) -> None:
        self.published: deque[EngineCoreOutputs] = deque()
        self.running: dict[str, int] = {}

    def get_supported_tasks(self) -> tuple[str, ...]:
        return ("generate",)

    def reset_mm_cache(self) -> None:
        pass

    def dp_engines_running(self) -> bool:
        return False

    def shutdown(self) -> None:
        pass

    def add_request(self, request: EngineCoreRequest) -> None:
        assert request.prompt_token_ids is not None
        assert request.sampling_params is not None
        num_tokens = len(request.prompt_token_ids)
        if num_tokens <= STEP_BUDGET:
            self.running[request.request_id] = request.sampling_params.max_tokens
            return
        error = RequestError(
            code="validation_error",
            message=f"The input's {num_tokens} tokens exceed the token budget "
            f"of one step ({STEP_BUDGET})",
        )
        self.published.append(
            EngineCoreOutputs(
                outputs=[
                    EngineCoreOutput(
                        request.request_id,
                        [],
                        finish_reason=FinishReason.ERROR,
                        error=error,
                    )
                ],
                finished_requests={request.request_id},
            )
        )

    def get_output(self) -> EngineCoreOutputs:
        if self.published:
            return self.published.popleft()
        outputs = [
            EngineCoreOutput(
                request_id, [TOKEN] * max_tokens, finish_reason=FinishReason.LENGTH
            )
            for request_id, max_tokens in self.running.items()
        ]
        self.running.clear()
        return EngineCoreOutputs(outputs=outputs)

    def abort_requests(self, request_ids: list[str]) -> None:
        for request_id in request_ids:
            self.running.pop(request_id, None)


def test_input_driven_model_refuses_a_custom_encoder_cache_manager():
    """A custom manager could keep entries that no request references."""
    base = EngineArgs(**_engine_kwargs(INPUT_DRIVEN_ARCH)).create_engine_config()
    manager_cls = "vllm.v1.core.encoder_cache_manager.EncoderCacheManager"

    with pytest.raises(
        ValueError,
        match="ec_manager_config.encoder_cache_manager_cls is not supported "
        "for this model",
    ):
        VllmConfig(
            model_config=base.model_config,
            cache_config=base.cache_config,
            scheduler_config=base.scheduler_config,
            ec_manager_config=EncoderCacheManagerConfig(
                encoder_cache_manager_cls=manager_cls
            ),
        )
