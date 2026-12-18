# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import copy
import itertools
import weakref
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm import (
    CompletionOutput,
    PromptType,
    RequestOutput,
    SamplingParams,
    TokensPrompt,
)
from vllm import logger as vllm_logger
from vllm.config import VllmConfig, WatermarkConfig
from vllm.entrypoints.generate.beam_search.offline import BeamSearchOfflineMixin
from vllm.entrypoints.generate.beam_search.online import BeamSearchOnlineMixin
from vllm.entrypoints.generate.beam_search.utils import (
    BeamSearchInstance,
    BeamSearchSequence,
)
from vllm.exceptions import VLLMValidationError
from vllm.inputs import EngineInput, TokensInput
from vllm.logprobs import FlatLogprobs, Logprob, SampleLogprobs
from vllm.sampling_params import (
    MAX_LOGPROB_TOKEN_IDS,
    BeamSearchParams,
    StructuredOutputsParams,
)
from vllm.v1.sample.ops.logprobs import beam_logit_rows, topk_logprob_ids
from vllm.v1.structured_output.backend_types import StructuredOutputBackend


@pytest.fixture
def reset_warning_once():
    vllm_logger._print_warning_once.cache_clear()
    yield
    vllm_logger._print_warning_once.cache_clear()


class _Tokenizer:
    eos_token_id = 0
    special_token_id = eos_token_id

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        if skip_special_tokens:
            token_ids = [
                token_id for token_id in token_ids if token_id != self.special_token_id
            ]
        return " ".join(str(token_id) for token_id in token_ids)


class _Renderer:
    def get_tokenizer(self) -> _Tokenizer:
        return _Tokenizer()


class _VllmConfig:
    watermark_config = WatermarkConfig(key=42)
    speculative_config = None
    model_config = SimpleNamespace(is_diffusion=False)

    def _check_supports_watermarking(self, params: BeamSearchParams) -> bool:
        return VllmConfig._check_supports_watermarking(cast(VllmConfig, self), params)


class _InputProcessor:
    vllm_config = _VllmConfig()
    generation_config_fields: dict[str, Any] = {}

    def resolve_watermarking(self, params):
        return self.vllm_config._check_supports_watermarking(params)


class _EngineClient:
    input_processor = _InputProcessor()

    async def generate(self, prompt, *args, **kwargs):
        assert args[0].watermarking is False
        yield RequestOutput(
            request_id=kwargs.get("request_id", "test-request"),
            prompt=prompt.get("prompt"),
            prompt_token_ids=prompt["prompt_token_ids"],
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text="",
                    token_ids=[],
                    cumulative_logprob=None,
                    logprobs=[
                        {
                            11: Logprob(logprob=-1.0),
                            12: Logprob(logprob=-2.0),
                            13: Logprob(logprob=-3.0),
                            14: Logprob(logprob=-4.0),
                            _Tokenizer.eos_token_id: Logprob(logprob=-0.1),
                        }
                    ],
                    finish_reason=None,
                )
            ],
            finished=True,
        )


class _AsyncServing(BeamSearchOnlineMixin):
    renderer = _Renderer()
    engine_client = _EngineClient()


@pytest.mark.asyncio
@pytest.mark.parametrize(("penalty", "winning_length"), [(1.0, 1), (2.0, 8)])
async def test_online_beam_search_bounds_finished_histories(
    monkeypatch, penalty, winning_length
):
    from vllm.entrypoints.generate.beam_search import online

    live = weakref.WeakValueDictionary[int, BeamSearchSequence]()

    class TrackedSequence(BeamSearchSequence):
        # Allow weak references for lifetime tracking in this test.
        pass

    def track_sequence(**kwargs):
        beam = TrackedSequence(**kwargs)
        if beam.finish_reason == "stop":
            live[id(beam)] = beam
        return beam

    width, steps = 2, 8
    monkeypatch.setattr(online, "BeamSearchSequence", track_sequence)
    monkeypatch.setattr(
        _InputProcessor, "generation_config_fields", {"eos_token_id": 12}
    )
    serving = _AsyncServing()
    client = _EngineClient()

    async def generate(prompt, params, *args, **kwargs):
        assert len(live) <= width
        step = len(prompt["prompt_token_ids"])
        result = await anext(client.generate(prompt, params))
        # Both EOS alternatives tie. At penalty=1 all lengths also tie,
        # while at penalty=2 a later completion must displace an earlier one.
        scores = {token: Logprob(-float(step)) for token in (0, 12)}
        if step < steps:
            scores[11] = Logprob(0.0)
        result.outputs[0].logprobs = [scores]
        yield result

    monkeypatch.setattr(serving.engine_client, "generate", generate)
    result = await anext(
        serving.beam_search(
            {"type": "token", "prompt_token_ids": [1]},
            "beam-test",
            BeamSearchParams(
                beam_width=width,
                max_tokens=steps,
                length_penalty=penalty,
                include_stop_str_in_output=True,
                watermarking=False,
            ),
        )
    )
    for output, eos in zip(result.outputs, (0, 12), strict=True):
        assert output.token_ids == [11] * (winning_length - 1) + [eos]
        assert output.cumulative_logprob == -float(winning_length)
        assert output.finish_reason == "stop"
        assert output.stop_reason == eos


@pytest.mark.asyncio
@pytest.mark.parametrize("response_logprobs", [None, 5, -1])
async def test_online_beam_search_response_logprobs(monkeypatch, response_logprobs):
    serving = _AsyncServing()
    client = _EngineClient()

    async def generate(prompt, params, *args, **kwargs):
        assert params.logprobs == (response_logprobs or 2)
        result = await anext(client.generate(prompt, params))
        # EOS ranks third. If admitted as a candidate on the first step,
        # it would beat the best two-token continuation.
        tokens = [11, 12, _Tokenizer.eos_token_id, 13, 14]
        if params.logprobs != -1:
            tokens = tokens[: params.logprobs]
        result.outputs[0].token_ids = [tokens[0]]
        result.outputs[0].logprobs = [
            {
                token: Logprob(logprob=-3.0 - rank, rank=rank)
                for rank, token in enumerate(tokens, 1)
            }
        ]
        yield result

    monkeypatch.setattr(serving.engine_client, "generate", generate)
    result = await anext(
        serving.beam_search(
            {"type": "token", "prompt_token_ids": [1]},
            "beam-test",
            BeamSearchParams(beam_width=1, max_tokens=2, length_penalty=0),
            response_logprobs=response_logprobs,
        )
    )
    output = result.outputs[0]
    assert output.token_ids == [11, 11]
    assert output.logprobs is not None
    expected_count = 2 if response_logprobs is None else 5
    assert [len(step) for step in output.logprobs] == [expected_count] * 2


@pytest.mark.parametrize("tensor_offsets", [False, True], ids=["host", "device"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_beam_logit_rows_for_expanded_requests(device, tensor_offsets):
    device = torch.device(device)
    starts = np.array([0, 2, 5, 7])
    offsets = torch.as_tensor(starts, device=device) if tensor_offsets else starts
    rows = beam_logit_rows(np.array([True, False, True]), device, offsets)
    assert torch.arange(7, device=device)[rows].tolist() == [0, 5]


def test_beam_topk_preserves_batch_invariant_order_for_other_rows():
    # More tied tokens than fit in the top-k. Only the beam row needs
    # a deterministic choice across the cutoff.
    logits = torch.zeros(2, 8)
    k = 3
    ids = topk_logprob_ids(logits, k, slice(0, 1), batch_invariant=True)
    assert ids[0].tolist() == list(range(k))
    expected = logits[1].topk(k).indices.sort().values
    assert torch.equal(ids[1], expected)


@pytest.mark.asyncio
async def test_wider_beam_logprobs_preserve_tied_candidates(monkeypatch):
    serving = _AsyncServing()
    client = _EngineClient()

    widths = []
    _peer_width = 0

    async def generate(prompt, params, *args, **kwargs):
        widths.append(params.logprobs)
        result = await anext(client.generate(prompt, params))
        # Mixed batches select at the maximum k then trim to each request.
        batch_k = max(params.logprobs, _peer_width)
        mask = [params._stable_logprob_topk]
        if _peer_width:
            mask.append(False)
        scores = torch.zeros((len(mask), 8))
        rows = beam_logit_rows(np.array(mask), scores.device)
        ids = topk_logprob_ids(scores, batch_k, rows)
        if _peer_width:
            assert torch.equal(ids[1], scores[1].topk(batch_k).indices)
        topk = ids[0, : params.logprobs].tolist()
        row = {7: Logprob(-3.0, rank=8)}
        row.update({t: Logprob(-2.0, rank=r) for r, t in enumerate(topk, 1)})
        result.outputs[0].token_ids = [7]
        logprobs = FlatLogprobs()
        logprobs.append(row)
        result.outputs[0].logprobs = logprobs
        yield result

    monkeypatch.setattr(serving.engine_client, "generate", generate)
    monkeypatch.setattr(_Tokenizer, "eos_token_id", 4)
    outcomes = []
    for k, _peer_width in [(2, 0), (2, 5), (5, 0)]:
        result = await anext(
            serving.beam_search(
                {"type": "token", "prompt_token_ids": [1]},
                "beam-test",
                BeamSearchParams(beam_width=1, max_tokens=2, length_penalty=0),
                response_logprobs=k,
            )
        )
        output = result.outputs[0]
        outcomes.append((list(output.token_ids), output.finish_reason))
        assert output.logprobs is not None
        for token, row in zip(output.token_ids, output.logprobs, strict=True):
            assert token in row
            assert set(row) == set(range(k))
    control, mixed, widened = outcomes
    assert len(control[0]) == 2 and control[1] == "length"
    assert mixed == widened == control
    assert widths == [2, 2, 2, 2, 5, 5]


@pytest.mark.asyncio
async def test_chat_beam_returns_top_alternative(monkeypatch):
    serving = _AsyncServing()
    client = _EngineClient()

    async def generate(prompt, params, *args, **kwargs):
        result = await anext(client.generate(prompt, params))
        result.outputs[0].logprobs = [
            {10: Logprob(-0.1, rank=1), 11: Logprob(-2.0, rank=2)}
        ]
        yield result

    monkeypatch.setattr(serving.engine_client, "generate", generate)
    output = await anext(
        serving.beam_search(
            {"type": "token", "prompt_token_ids": [1]},
            "beam-test",
            BeamSearchParams(beam_width=2, max_tokens=1),
            response_logprobs=1,
        )
    )
    first, second = output.outputs
    assert first.token_ids == [10]
    assert second.token_ids == [11]
    # Chat takes the first entry for top_logprobs=1 and looks up the emitted
    # token separately. Both beams came from the same next-token distribution.
    assert first.logprobs is not None and second.logprobs is not None
    assert list(first.logprobs[0]) == [10]
    assert list(second.logprobs[0]) == [10, 11]


class _OfflineServing(BeamSearchOfflineMixin):
    renderer = _Renderer()
    llm_engine = _EngineClient()
    model_config = MagicMock(max_model_len=128)

    def _preprocess_cmpl(
        self,
        prompts: Sequence[PromptType],
        tokenization_kwargs: dict[str, Any] | None = None,
        mm_processor_kwargs: dict[str, Any] | None = None,
    ) -> Sequence[EngineInput]:
        return cast(Sequence[EngineInput], prompts)

    def _lora_request_to_seq(self, lora_request, num_requests):
        return [None] * num_requests

    def _beam_search_step(
        self,
        instances_batch: list[BeamSearchInstance],
        base_sampling_params: SamplingParams,
        eos_token_ids: set[int],
        ignore_eos: bool,
        beam_width: int,
        sort_beams_key: Callable[..., Any],
        structured_output_backend: StructuredOutputBackend | None,
        structured_output_key: tuple[Any, ...] | None,
        structured_output_bitmask: torch.Tensor | None,
    ) -> bool:
        assert base_sampling_params.watermarking is False
        return True


@pytest.mark.asyncio
@pytest.mark.parametrize("offline", [False, True])
@pytest.mark.parametrize("config_eos", [None, 11, [0, 11]])
@pytest.mark.parametrize("ignore_eos", [False, True])
async def test_beam_search_respects_generation_config_eos(
    monkeypatch, offline: bool, config_eos: int | list[int] | None, ignore_eos: bool
) -> None:
    """Model-specific end-of-turn tokens must finish beams like tokenizer EOS."""
    monkeypatch.setattr(
        _InputProcessor, "generation_config_fields", {"eos_token_id": config_eos}
    )
    prompt: TokensInput = {
        "type": "token",
        "prompt_token_ids": [1],
    }
    params = BeamSearchParams(
        beam_width=1,
        max_tokens=3,
        ignore_eos=ignore_eos,
        include_stop_str_in_output=True,
        watermarking=False,
    )
    result = await anext(
        _EngineClient().generate(prompt, SamplingParams(watermarking=False))
    )
    result.outputs[0].logprobs = [{11: Logprob(-0.1)}]
    should_stop = config_eos is not None and not ignore_eos
    expected_tokens = [11] if should_stop else [11, 11, 11]
    engine_params: list[SamplingParams] = []

    if offline:
        offline_serving = _OfflineServing()
        monkeypatch.setattr(
            _OfflineServing,
            "_beam_search_step",
            BeamSearchOfflineMixin._beam_search_step,
        )

        def render_and_run_requests(*, params, **kwargs):
            engine_params.extend(params)
            return [result]

        monkeypatch.setattr(
            offline_serving, "_render_and_run_requests", render_and_run_requests
        )
        beam = offline_serving.beam_search(cast(list, [prompt]), params)[0].sequences[0]
        assert beam.tokens == [1, *expected_tokens]
    else:

        async def generate(engine_prompt, sampling_params, *args, **kwargs):
            engine_params.append(sampling_params)
            yield result

        online_serving = _AsyncServing()
        monkeypatch.setattr(online_serving.engine_client, "generate", generate)
        output = (
            await anext(online_serving.beam_search(prompt, "request", params))
        ).outputs[0]
        assert output.token_ids == expected_tokens
        assert output.finish_reason == ("stop" if should_stop else "length")
        assert output.stop_reason == (11 if should_stop else None)

    # The engine validates stop_token_ids against the vocab before it applies
    # the generation config, so the config EOS ids must not be copied into them.
    assert engine_params
    assert all(not p.stop_token_ids for p in engine_params)


@pytest.mark.asyncio
@pytest.mark.parametrize("offline", [False, True])
async def test_beam_search_score_ignores_prompt_length(
    monkeypatch, offline: bool
) -> None:
    """Beams are ranked by generated length only, as in Transformers."""
    # Long enough that counting the prompt would let the EOS beam win.
    prompt_len = 50
    prompt: TokensInput = {"type": "token", "prompt_token_ids": [1] * prompt_len}
    params = BeamSearchParams(
        beam_width=1, max_tokens=2, length_penalty=1.0, watermarking=False
    )
    eos = _Tokenizer.eos_token_id
    # Mean logprobs: [eos] -1.0, [11, eos] -0.85, [11, 11] -0.8.
    results = []
    for logprobs in (
        {eos: Logprob(-1.0), 11: Logprob(-1.5)},
        {11: Logprob(-0.1), eos: Logprob(-0.2)},
    ):
        result = await anext(
            _EngineClient().generate(prompt, SamplingParams(watermarking=False))
        )
        result.outputs[0].logprobs = [logprobs]
        results.append(result)

    def step_result(engine_prompt) -> RequestOutput:
        return results[len(engine_prompt["prompt_token_ids"]) - prompt_len]

    if offline:
        offline_serving = _OfflineServing()
        monkeypatch.setattr(
            _OfflineServing,
            "_beam_search_step",
            BeamSearchOfflineMixin._beam_search_step,
        )

        def render_and_run_requests(*, prompts, **kwargs):
            return [step_result(p) for p in prompts]

        monkeypatch.setattr(
            offline_serving, "_render_and_run_requests", render_and_run_requests
        )
        beam = offline_serving.beam_search(cast(list, [prompt]), params)[0].sequences[0]
        assert beam.tokens[prompt_len:] == [11, 11]
    else:

        async def generate(engine_prompt, *args, **kwargs):
            yield step_result(engine_prompt)

        online_serving = _AsyncServing()
        monkeypatch.setattr(online_serving.engine_client, "generate", generate)
        output = (
            await anext(online_serving.beam_search(prompt, "request", params))
        ).outputs[0]
        assert output.token_ids == [11, 11]


@pytest.mark.asyncio
@pytest.mark.parametrize("priority", [None, -9, 12])
async def test_beam_search_preserves_priority_for_every_step(monkeypatch, priority):
    """All beam expansion requests retain the caller's scheduling priority."""
    priorities = []
    original_generate = _EngineClient().generate

    async def generate(prompt, *args, priority=0, **kwargs):
        priorities.append(priority)
        async for output in original_generate(prompt, *args, **kwargs):
            yield output

    serving = _AsyncServing()
    monkeypatch.setattr(serving.engine_client, "generate", generate)
    prompt: TokensInput = {
        "type": "token",
        "prompt": "prompt",
        "prompt_token_ids": [1],
    }
    params = BeamSearchParams(
        beam_width=2, max_tokens=2, ignore_eos=True, watermarking=False
    )
    kwargs = {} if priority is None else {"priority": priority}
    outputs = [
        output
        async for output in serving.beam_search(prompt, "request", params, **kwargs)
    ]

    assert len(outputs) == 1
    assert priorities == [priority or 0] * 3


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrency_limit", [None, 1])
@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"priority": None},
        {"priority": -7},
        {"priority": [-9, 12]},
        {"priority": (0, -5)},
    ],
)
async def test_offline_beam_search_preserves_prompt_priorities(
    monkeypatch, concurrency_limit, structured, kwargs
):
    """Expanded beams retain prompt priority through real request submission."""
    serving = _OfflineServing()
    monkeypatch.setattr(serving, "request_counter", itertools.count(), raising=False)
    submitted = []
    pending = []
    template = await anext(
        _EngineClient().generate(
            {"type": "token", "prompt_token_ids": [1]},
            SamplingParams(watermarking=False),
        )
    )

    def add_request(request_id, prompt, params, *, priority=0, **unused):
        submitted.append((prompt["prompt_token_ids"].copy(), priority))
        output = copy.deepcopy(template)
        output.request_id = request_id
        output.prompt_token_ids = prompt["prompt_token_ids"]
        if prompt["prompt_token_ids"][0] == 1 and len(prompt["prompt_token_ids"]) > 1:
            output.outputs[0].logprobs = [{0: Logprob(-0.1)}]
        pending.append(output)
        return request_id

    def step():
        outputs = pending.copy()
        pending.clear()
        return outputs

    engine = SimpleNamespace(
        input_processor=_InputProcessor(),
        add_request=add_request,
        has_unfinished_requests=lambda: bool(pending),
        step=step,
    )
    monkeypatch.setattr(serving, "llm_engine", engine)
    monkeypatch.setattr(
        _OfflineServing, "_beam_search_step", BeamSearchOfflineMixin._beam_search_step
    )
    monkeypatch.setattr(serving, "_resolve_mm_lora", lambda prompt, lora: lora)
    if structured:
        monkeypatch.setattr(
            serving,
            "_init_beam_search_structured_output",
            lambda params, tokenizer: (
                MagicMock(),
                ("regex", ".*"),
                torch.zeros((1, 1)),
            ),
        )

        def build_params(beams, params, *args):
            return [
                None
                if beam.tokens[0] == 1 and len(beam.tokens) > 1
                else (params, [11, 12])
                for beam in beams
            ]

        monkeypatch.setattr(serving, "_build_beam_sampling_params", build_params)
    prompts = [{"type": "token", "prompt_token_ids": [i]} for i in (1, 2)]
    outputs = serving.beam_search(
        cast(list, prompts),
        BeamSearchParams(
            beam_width=2,
            max_tokens=3,
            watermarking=False,
            structured_outputs=StructuredOutputsParams(regex=".*")
            if structured
            else None,
        ),
        concurrency_limit=concurrency_limit,
        **kwargs,
    )

    priority = kwargs.get("priority")
    expected = (
        list(priority) if isinstance(priority, (list, tuple)) else [priority or 0] * 2
    )
    assert len(outputs) == 2
    assert all(len(output.sequences) == 2 for output in outputs)
    assert submitted
    assert all(p == expected[tokens[0] - 1] for tokens, p in submitted)
    assert (
        any(tokens[0] == 1 and len(tokens) == 2 for tokens, _ in submitted)
        is not structured
    )
    assert any(tokens[0] == 2 and len(tokens) == 3 for tokens, _ in submitted)
    assert not any(tokens[0] == 1 and len(tokens) == 3 for tokens, _ in submitted)


def test_offline_beam_search_rejects_mismatched_priorities():
    serving = _OfflineServing()
    with pytest.raises(VLLMValidationError, match="lengths of prompts"):
        serving.beam_search(
            [{"prompt_token_ids": [1]}, {"prompt_token_ids": [2]}],
            BeamSearchParams(beam_width=2, max_tokens=1, watermarking=False),
            priority=[-9],
        )


@pytest.mark.asyncio
async def test_beam_search_handles_extra_logprob_candidates() -> None:
    prompt: TokensInput = {
        "type": "token",
        "prompt": "prompt",
        "prompt_token_ids": [1],
    }
    params = BeamSearchParams(beam_width=2, max_tokens=1, watermarking=False)

    outputs = [
        output
        async for output in _AsyncServing().beam_search(prompt, "request", params)
    ]

    assert len(outputs) == 1
    assert outputs[0].outputs[0].finish_reason == "stop"
    assert outputs[0].outputs[0].token_ids == []
    assert outputs[0].outputs[0].cumulative_logprob == pytest.approx(-0.1)


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [RuntimeError, asyncio.CancelledError])
async def test_beam_search_cleans_up_siblings_after_failure(
    monkeypatch, error_type: type[BaseException]
) -> None:
    """A failed candidate must not leave another engine request running."""
    sibling_started = asyncio.Event()
    sibling_closed = asyncio.Event()
    tasks: list[asyncio.Task[Any]] = []

    async def generate(prompt, *args, **kwargs):
        if len(prompt["prompt_token_ids"]) == 1:
            result = await anext(_EngineClient().generate(prompt, *args, **kwargs))
            result.outputs[0].logprobs = [{11: Logprob(-0.1), 12: Logprob(-0.2)}]
            yield result
            return

        task = asyncio.current_task()
        assert task is not None
        tasks.append(task)
        if prompt["prompt_token_ids"][-1] == 11:
            await sibling_started.wait()
            raise error_type("beam failed")

        try:
            sibling_started.set()
            await asyncio.Event().wait()
        finally:
            # Cleanup may itself need to yield, as when aborting an engine request.
            await asyncio.sleep(0)
            sibling_closed.set()

    serving = _AsyncServing()
    monkeypatch.setattr(serving.engine_client, "generate", generate)
    prompt: TokensInput = {
        "type": "token",
        "prompt": "prompt",
        "prompt_token_ids": [1],
    }
    output = serving.beam_search(
        prompt,
        "request",
        BeamSearchParams(
            beam_width=2, max_tokens=2, ignore_eos=True, watermarking=False
        ),
    )
    try:
        with pytest.raises(error_type, match="beam failed"):
            await asyncio.wait_for(anext(output), timeout=2)
        cleaned_up = sibling_closed.is_set()
        pending = [task for task in tasks if not task.done()]
    finally:
        # Keep the regression safe to run against the unfixed implementation.
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await output.aclose()

    assert cleaned_up, "Sibling cleanup did not finish before failure propagated"
    assert not pending, "A beam request was left running after beam search failed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("skip_special_tokens", "expected_text"),
    [
        pytest.param(True, "", id="skip"),
        pytest.param(False, "0", id="keep"),
    ],
)
async def test_beam_search_respects_skip_special_tokens(
    skip_special_tokens: bool, expected_text: str
) -> None:
    prompt: TokensInput = {
        "type": "token",
        "prompt": "prompt",
        "prompt_token_ids": [1],
    }
    params = BeamSearchParams(
        beam_width=1,
        max_tokens=1,
        ignore_eos=True,
        skip_special_tokens=skip_special_tokens,
        watermarking=False,
    )

    outputs = [
        output
        async for output in _AsyncServing().beam_search(prompt, "request", params)
    ]

    assert outputs[0].outputs[0].text == expected_text
    assert outputs[0].outputs[0].token_ids == [_Tokenizer.special_token_id]


@pytest.mark.asyncio
@pytest.mark.parametrize(("abort_after", "prompt_token"), [(0, 1), (1, 1), (0, 0)])
@pytest.mark.parametrize("terminal_logprobs", [None, [], [{11: Logprob(-0.1)}]])
async def test_beam_search_abort_returns_partial_outputs(
    monkeypatch,
    abort_after: int,
    prompt_token: int,
    terminal_logprobs: SampleLogprobs | None,
) -> None:
    """Abort returns each beam's tokens and scores from the last completed step."""
    calls = 0

    async def generate(prompt, *args, **kwargs):
        nonlocal calls
        calls += 1
        depth = len(prompt["prompt_token_ids"]) - 1
        assert depth <= abort_after, "Beam search continued after abort"
        result = await anext(_EngineClient().generate(prompt, *args, **kwargs))
        output = result.outputs[0]
        output.token_ids = [11]
        output.logprobs = [{11: Logprob(-0.1), 12: Logprob(-0.2)}]
        output.finish_reason = "length"
        if depth == abort_after and prompt["prompt_token_ids"][-1] != 12:
            output.token_ids = []
            output.logprobs = terminal_logprobs
            output.finish_reason = "abort"
        yield result

    serving = _AsyncServing()
    monkeypatch.setattr(serving.engine_client, "generate", generate)
    prompt: TokensInput = {
        "type": "token",
        "prompt": "prompt",
        "prompt_token_ids": [prompt_token],
    }
    outputs = [
        output
        async for output in serving.beam_search(
            prompt,
            "request",
            BeamSearchParams(beam_width=2, max_tokens=4, watermarking=False),
        )
    ]

    assert calls == 1 + 2 * abort_after
    assert len(outputs) == 1
    assert outputs[0].finished
    assert outputs[0].request_id == "request"
    expected_tokens = [[11], [12]] if abort_after else [[]]
    assert [output.token_ids for output in outputs[0].outputs] == expected_tokens
    for output in outputs[0].outputs:
        assert output.finish_reason == "abort"
        assert output.text == _Tokenizer().decode(list(output.token_ids))
        assert output.logprobs is not None
        assert len(output.logprobs) == abort_after
    assert outputs[0].outputs[0].cumulative_logprob == pytest.approx(-0.1 * abort_after)


@pytest.mark.asyncio
async def test_beam_search_warns_and_disables_watermarking(
    caplog_vllm, reset_warning_once
) -> None:
    prompt = {
        "type": "token",
        "prompt": "prompt",
        "prompt_token_ids": [1],
    }
    params = BeamSearchParams(beam_width=2, max_tokens=1)

    with caplog_vllm.at_level("WARNING"):
        output = await anext(_AsyncServing().beam_search(prompt, "request", params))

    assert "beam search requests will run without watermarking" in caplog_vllm.text
    # The caller's params object is never rewritten by admission.
    assert params.watermarking is None
    assert output.finished


def test_offline_beam_search_warns_and_disables_watermarking(
    caplog_vllm, reset_warning_once
) -> None:
    params = BeamSearchParams(beam_width=2, max_tokens=1)

    with caplog_vllm.at_level("WARNING"):
        outputs = _OfflineServing().beam_search(
            cast(list[PromptType], [{"type": "token", "prompt_token_ids": [1]}]),
            params,
        )

    assert "beam search requests will run without watermarking" in caplog_vllm.text
    # The caller's params object is never rewritten by admission.
    assert params.watermarking is None
    assert len(outputs) == 1


def test_offline_beam_search_disables_internal_watermarking() -> None:
    outputs = _OfflineServing().beam_search(
        cast(list[PromptType], [{"type": "token", "prompt_token_ids": [1]}]),
        BeamSearchParams(beam_width=2, max_tokens=1, watermarking=False),
    )

    assert len(outputs) == 1


def test_offline_structured_beam_search_disables_internal_watermarking() -> None:
    grammar = MagicMock()
    grammar.is_terminated.return_value = False
    grammar.fill_bitmask.side_effect = lambda bitmask, index: bitmask[index].fill_(1)
    backend = MagicMock()
    backend.compile_grammar.return_value = grammar
    serving = _OfflineServing()
    serving.model_config = MagicMock()
    serving.model_config.get_vocab_size.return_value = 32
    beam = BeamSearchSequence(
        orig_prompt={"type": "token", "prompt_token_ids": [1]},
        tokens=[1],
        logprobs=[],
    )

    base_params = SamplingParams(
        logprobs=2,
        watermarking=False,
        skip_clone=True,
    )
    entries = serving._build_beam_sampling_params(
        [beam],
        base_params,
        backend,
        ("regex", ".*"),
        torch.zeros((1, 1), dtype=torch.int32),
    )

    assert entries[0] is not None
    beam_params = entries[0][0]
    assert beam_params is not base_params
    assert beam_params.logprobs == base_params.logprobs
    assert beam_params.watermarking is False
    assert beam_params.allowed_token_ids == [0]
    assert base_params.allowed_token_ids is None


@pytest.mark.asyncio
@pytest.mark.parametrize("offline", [False, True])
@pytest.mark.parametrize("exhausted", [False, True])
async def test_explicit_beam_allowlist_uses_exact_scores(offline, exhausted):
    prompt: TokensInput = {"type": "token", "prompt_token_ids": [1]}
    base = SamplingParams(watermarking=False)
    template = [r async for r in _EngineClient().generate(prompt, base)][0]
    template.outputs[0].logprobs[0] = dict(
        reversed(list(template.outputs[0].logprobs[0].items()))
    )
    calls = []
    if exhausted:
        for logprob in template.outputs[0].logprobs[0].values():
            logprob.logprob = float("-inf")

    def score(params):
        assert params.logprob_token_ids == [13, 14]
        assert params.logprobs is None and params.allowed_token_ids is None
        calls.append(params)
        return template

    class Client(_EngineClient):
        async def generate(self, prompt, params, *args, **kwargs):
            yield score(params)

    class Offline(_OfflineServing):
        _beam_search_step = BeamSearchOfflineMixin._beam_search_step

        def _render_and_run_requests(self, prompts, params, output_type, **kwargs):
            return [score(p) for p in params]

    params = BeamSearchParams(beam_width=2, max_tokens=2, allowed_token_ids=[13, 14])
    ids: list[Sequence[int]]
    scores: list[float | None]
    if offline:
        result = (
            Offline().beam_search([cast(TokensPrompt, prompt)], params)[0].sequences
        )
        ids = [b.tokens[1:] for b in result]
        scores = [b.cum_logprob for b in result]
        step_scores = [step for b in result for step in b.logprobs]
    else:
        serving = _AsyncServing()
        serving.engine_client = Client()
        online_result = [r async for r in serving.beam_search(prompt, "test", params)][
            0
        ]
        ids = [b.token_ids for b in online_result.outputs]
        scores = [b.cumulative_logprob for b in online_result.outputs]
        step_scores = [
            step for b in online_result.outputs for step in (b.logprobs or [])
        ]
    if exhausted:
        assert len(calls) == 1
        assert ids == scores == []
        return
    assert len(calls) == 3
    assert ids[0] == [13, 13] and all(set(x) <= {13, 14} for x in ids)
    assert scores == [-6.0, -7.0]
    assert all(list(step) == [13, 14] for step in step_scores)
    assert all(score.rank is None for step in step_scores for score in step.values())


@pytest.mark.parametrize(
    "case", ["empty", "grammar", "spec", "diffusion", "size", "id"]
)
def test_beam_allowlist_rejects_unsupported_requests(case):
    config = SimpleNamespace(
        speculative_config=object() if case == "spec" else None,
        model_config=SimpleNamespace(
            is_diffusion=case == "diffusion",
            max_logprobs=20,
            get_vocab_size=lambda: 256,
        ),
    )
    oversized = [13] * (MAX_LOGPROB_TOKEN_IDS + 1)
    ids = {"empty": [], "size": oversized, "id": [256]}.get(case, [13])
    params = BeamSearchParams(2, 1, allowed_token_ids=ids)
    if case == "grammar":
        params.structured_outputs = StructuredOutputsParams(regex="a")
    sampling = SamplingParams(logprobs=4)
    with pytest.raises((ValueError, VLLMValidationError)):
        params.configure_logprobs(sampling, config)
        sampling._validate_logprobs(config.model_config)
