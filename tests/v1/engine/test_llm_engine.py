# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import random
from copy import deepcopy
from itertools import chain
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, call

import pytest

from vllm import LLM, TokensPrompt
from vllm.exceptions import ProfilerAlreadyActiveError
from vllm.outputs import CompletionOutput
from vllm.sampling_params import (
    RequestOutputKind,
    SamplingParams,
    StructuredOutputsParams,
)
from vllm.v1.engine.llm_engine import LLMEngine
from vllm.v1.metrics.reader import Counter, Gauge, Histogram, Metric, Vector

if TYPE_CHECKING:
    from tests.conftest import VllmRunner
else:
    VllmRunner = object

MODEL = "facebook/opt-125m"
DTYPE = "half"


@pytest.mark.skip_global_cleanup
def test_step_invalidates_mm_processor_cache_misses():
    engine = object.__new__(LLMEngine)
    engine.should_execute_dummy_batch = False
    engine.dp_group = None
    engine.collect_stats = False
    engine.logger_manager = None

    mm_processor_cache = MagicMock()
    engine.renderer = MagicMock(mm_processor_cache=mm_processor_cache)

    engine_core_output = MagicMock(
        mm_cache_miss_hashes=["missing-hash-1", "missing-hash-2"]
    )
    outputs = MagicMock(
        outputs=[engine_core_output],
        timestamp=0.0,
        scheduler_stats=None,
    )
    engine.engine_core = MagicMock()
    engine.engine_core.get_output.return_value = outputs

    processed_outputs = MagicMock(reqs_to_abort=[], request_outputs=[])
    engine.output_processor = MagicMock()
    engine.output_processor.process_outputs.return_value = processed_outputs

    assert engine.step() == []
    assert mm_processor_cache.invalidate.call_args_list == [
        call("missing-hash-1"),
        call("missing-hash-2"),
    ]


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("model_executed", [True, False])
def test_dp_step_runs_dummy_batch_when_no_forward(model_executed: bool):
    """Each DP rank must join one forward per step (in-process DP / external
    launcher). A step whose engine-core step ran no forward (e.g. async
    scheduling skips requests that already reached max_tokens) must run a
    dummy batch, or the other ranks hang in their forward's DP sync."""
    engine = object.__new__(LLMEngine)
    engine.should_execute_dummy_batch = False
    engine.dp_group = MagicMock()
    engine.external_launcher_dp = True
    engine.collect_stats = False
    engine.logger_manager = None
    engine.renderer = MagicMock(mm_processor_cache=None)
    engine.engine_core = MagicMock()
    engine.engine_core.get_output.return_value = MagicMock(
        outputs=[], timestamp=0.0, scheduler_stats=None
    )
    engine.engine_core.last_step_model_executed = model_executed
    engine.output_processor = MagicMock()
    engine.output_processor.process_outputs.return_value = MagicMock(
        reqs_to_abort=[], request_outputs=[]
    )

    engine.step()

    assert engine.engine_core.execute_dummy_batch.call_count == (
        0 if model_executed else 1
    )


def test_checkpoint_prepare_on_startup_requires_engine_core_process():
    """An in-process engine core never prepares, so the flag is refused."""
    vllm_config = MagicMock()
    vllm_config.model_config.checkpoint_prepare_on_startup = True
    with pytest.raises(ValueError, match="VLLM_ENABLE_V1_MULTIPROCESSING"):
        LLMEngine(vllm_config, MagicMock(), log_stats=False)


def test_duplicate_profile_start_rejected_before_engine_core_dispatch():
    engine = object.__new__(LLMEngine)
    engine.engine_core = MagicMock()
    engine._profile_session_active = False

    engine.start_profile("first")

    with pytest.raises(ProfilerAlreadyActiveError):
        engine.start_profile("duplicate")

    engine.engine_core.profile.assert_called_once_with(
        True, "first", None, None, profiler_kwargs=None
    )


def test_profiler_kwargs_passed_to_engine_core():
    engine = object.__new__(LLMEngine)
    engine.engine_core = MagicMock()
    engine._profile_session_active = False

    engine.start_profile("prefix", profiler_kwargs={"record_shapes": True})
    engine.engine_core.profile.assert_called_once_with(
        True, "prefix", None, None, profiler_kwargs={"record_shapes": True}
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"profile_prefix": "../trace"},
        {"delay_iterations": -1},
        {"max_iterations": -1},
    ],
)
def test_invalid_profile_controls_rejected_before_engine_core_dispatch(kwargs):
    engine = object.__new__(LLMEngine)
    engine.engine_core = MagicMock()
    engine._profile_session_active = False

    with pytest.raises(ValueError):
        engine.start_profile(**kwargs)

    engine.engine_core.profile.assert_not_called()


def _vllm_model(
    apc: bool,
    vllm_runner: type[VllmRunner],
    *,
    skip_tokenizer_init: bool = False,
):
    """Set up VllmRunner instance."""
    return vllm_runner(
        MODEL,
        dtype=DTYPE,
        max_model_len=128,
        enforce_eager=True,
        enable_prefix_caching=apc,
        gpu_memory_utilization=0.5,
        skip_tokenizer_init=skip_tokenizer_init,
    )


@pytest.fixture(
    # Function scope decouples tests & allows
    # env var adjustment via monkeypatch
    scope="function",
    # Prefix caching
    params=[False, True],
)
def vllm_model(vllm_runner, request):
    """VllmRunner test fixture parameterized by APC True/False."""
    with _vllm_model(request.param, vllm_runner) as vllm_model:
        yield vllm_model


@pytest.fixture(
    # Function scope decouples tests & allows
    # env var adjustment via monkeypatch
    scope="function",
    # Prefix caching
    params=[False, True],
)
def vllm_model_skip_tokenizer_init(vllm_runner, request):
    """VllmRunner test fixture with APC."""
    with _vllm_model(
        request.param,
        vllm_runner,
        skip_tokenizer_init=True,
    ) as vllm_model:
        yield vllm_model


def _get_test_sampling_params(
    prompt_list: list[str],
    seed: int | None = 42,
    structured_outputs: bool = False,
) -> tuple[list[SamplingParams], list[int]]:
    """Generate random sampling params for a batch."""
    rng = random.Random(seed)

    def get_mostly_n_gt1() -> int:
        r"""Mostly n \in [2,20], ~1/3 n=1."""
        x = rng.randint(0, 28)
        if x < 10:
            return 1
        else:
            return x - 8

    n_list = [get_mostly_n_gt1() for _ in range(len(prompt_list))]
    # High temperature to maximize the chance of unique completions
    return [
        SamplingParams(
            temperature=0.95,
            top_p=0.95,
            n=n,
            seed=seed,
            structured_outputs=StructuredOutputsParams(regex="[0-9]+")
            if structured_outputs
            else None,
        )
        for n in n_list
    ], n_list


def test_compatibility_with_skip_tokenizer_init(
    vllm_model_skip_tokenizer_init: VllmRunner,
    example_prompts: list[str],
):
    # Case 1: Structured output request should raise an error.
    sampling_params_list, _ = _get_test_sampling_params(
        example_prompts,
        structured_outputs=True,
    )
    llm: LLM = vllm_model_skip_tokenizer_init.llm
    with pytest.raises(ValueError):
        _ = llm.generate(example_prompts, sampling_params_list)


def test_parallel_sampling(vllm_model, example_prompts) -> None:
    """Test passes if parallel sampling `n>1` yields `n` unique completions.

    Args:
      vllm_model: VllmRunner instance under test.
      example_prompt: test fixture providing prompts for testing.

    """
    sampling_params_list, n_list = _get_test_sampling_params(example_prompts)
    llm: LLM = vllm_model.llm
    outputs = llm.generate(example_prompts, sampling_params_list)

    # Validate each request response
    for out, n in zip(outputs, n_list):
        completion_counts: dict[str, int] = {}
        # Assert correct number of completions
        assert len(out.outputs) == n, f"{len(out.outputs)} completions; {n} expected."
        for idx in range(n):
            comp = out.outputs[idx]
            # Assert correct completion indices
            assert comp.index == idx, f"Index {comp.index}; expected {idx}."
            text = comp.text
            completion_counts[text] = completion_counts.get(text, 0) + 1
        # Assert unique completions
        if len(completion_counts) != n:
            repeats = {txt: num for (txt, num) in completion_counts.items() if num > 1}
            raise AssertionError(
                f"{len(completion_counts)} unique completions; expected"
                f" {n}. Repeats: {repeats}"
            )


@pytest.mark.parametrize("output_kind", list(RequestOutputKind))
def test_llm_engine_parallel_sampling_output_kind(
    vllm_runner, output_kind: RequestOutputKind
) -> None:
    """Check parallel completions and their emission through LLMEngine.step."""
    n = 3
    max_tokens = 8
    request_id = f"parallel-sampling-{output_kind.name.lower()}"
    sampling_params = SamplingParams(
        n=n,
        max_tokens=max_tokens,
        # Make the expected token count independent of sampled EOS tokens.
        ignore_eos=True,
        seed=33,
        output_kind=output_kind,
    )

    with _vllm_model(False, vllm_runner) as vllm_model:
        engine = vllm_model.llm.llm_engine
        engine.add_request(request_id, "Hello my name is", sampling_params)

        request_outputs_by_step = []
        while engine.has_unfinished_requests():
            # Token lists can be updated in place by subsequent engine steps.
            request_outputs_by_step.append(deepcopy(engine.step()))

    # Streaming updates may contain only a subset of the parallel completions.
    # Keep each completion's history, including its final update, by index.
    expected_indices = set(range(n))
    updates_by_index: dict[int, list[CompletionOutput]] = {i: [] for i in range(n)}
    finished_indices: set[int] = set()

    for request_output in chain.from_iterable(request_outputs_by_step):
        assert request_output.request_id == request_id

        indices = [completion.index for completion in request_output.outputs]
        assert indices
        assert len(indices) == len(set(indices))
        assert set(indices) <= expected_indices

        for completion in request_output.outputs:
            index = completion.index
            assert index not in finished_indices, "Completion emitted after finishing"
            updates_by_index[index].append(completion)

            if completion.finished():
                assert completion.finish_reason == "length"
                finished_indices.add(index)

        # The parent finishes exactly when all of its completions have finished.
        assert request_output.finished == (finished_indices == expected_indices)

    assert finished_indices == expected_indices

    token_counts = {}
    if output_kind == RequestOutputKind.FINAL_ONLY:
        assert all(not outputs for outputs in request_outputs_by_step[:-1])
        assert len(request_outputs_by_step[-1]) == 1
        for index, updates in updates_by_index.items():
            token_counts[index] = len(updates[0].token_ids)

    elif output_kind == RequestOutputKind.CUMULATIVE:
        for index, updates in updates_by_index.items():
            for previous, current in zip(updates, updates[1:]):
                prefix = previous.token_ids
                assert current.token_ids[: len(prefix)] == prefix
            token_counts[index] = len(updates[-1].token_ids)

    elif output_kind == RequestOutputKind.DELTA:
        for index, updates in updates_by_index.items():
            token_counts[index] = sum(len(update.token_ids) for update in updates)

    else:
        pytest.fail(f"Unhandled output kind: {output_kind}")

    assert token_counts == dict.fromkeys(expected_indices, max_tokens)


def test_parallel_sampling_num_cached_tokens(vllm_runner) -> None:
    """An `n>1` request reports prompt cache usage like an `n=1` request: a
    child hitting blocks its sibling just wrote is not a prefix cache hit."""
    prompt = TokensPrompt(prompt_token_ids=list(range(100, 220)))
    params = SamplingParams(n=4, temperature=1.0, seed=0, max_tokens=1)
    with _vllm_model(True, vllm_runner) as vllm_model:
        llm: LLM = vllm_model.llm
        [cold] = llm.generate(prompt, params)
        [warm] = llm.generate(prompt, params)
        [warm_n1] = llm.generate(prompt, SamplingParams(max_tokens=1))

    assert warm_n1.num_cached_tokens is not None
    assert warm_n1.num_cached_tokens > 0
    assert cold.num_cached_tokens == 0
    assert cold.num_cache_creation_tokens == warm_n1.num_cached_tokens
    assert warm.num_cached_tokens == warm_n1.num_cached_tokens


def test_engine_metrics(vllm_runner, example_prompts):
    max_tokens = 100
    # Use spec decoding to test num_accepted_tokens_per_pos
    speculative_config = {
        "method": "ngram",
        "prompt_lookup_max": 5,
        "prompt_lookup_min": 3,
        "num_speculative_tokens": 5,
    }

    with vllm_runner(
        MODEL,
        speculative_config=speculative_config,
        disable_log_stats=False,
    ) as vllm_model:
        llm: LLM = vllm_model.llm
        sampling_params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        outputs = llm.generate(example_prompts, sampling_params)

        n_prompts = len(example_prompts)
        assert len(outputs) == n_prompts

        total_tokens = 0
        for out in outputs:
            assert len(out.outputs) == 1
            total_tokens += len(out.outputs[0].token_ids)
        assert total_tokens == max_tokens * n_prompts

        metrics = llm.get_metrics()

        def find_metric(name) -> list[Metric]:
            found = []
            for metric in metrics:
                if metric.name == name:
                    found.append(metric)
            return found

        num_requests_running = find_metric("vllm:num_requests_running")
        assert len(num_requests_running) == 1
        assert isinstance(num_requests_running[0], Gauge)
        assert num_requests_running[0].value == 0.0

        generation_tokens = find_metric("vllm:generation_tokens")
        assert len(generation_tokens) == 1
        assert isinstance(generation_tokens[0], Counter)
        assert generation_tokens[0].value == total_tokens

        request_generation_tokens = find_metric("vllm:request_generation_tokens")
        assert len(request_generation_tokens) == 1
        assert isinstance(request_generation_tokens[0], Histogram)
        assert "+Inf" in request_generation_tokens[0].buckets
        assert request_generation_tokens[0].buckets["+Inf"] == n_prompts
        assert request_generation_tokens[0].count == n_prompts
        assert request_generation_tokens[0].sum == total_tokens

        num_accepted_tokens_per_pos = find_metric(
            "vllm:spec_decode_num_accepted_tokens_per_pos"
        )
        assert len(num_accepted_tokens_per_pos) == 1
        assert isinstance(num_accepted_tokens_per_pos[0], Vector)
        assert len(num_accepted_tokens_per_pos[0].values) == 5


@pytest.mark.parametrize("model", ["meta-llama/Llama-3.2-1B-Instruct"])
def test_skip_tokenizer_initialization(model: str):
    # This test checks if the flag skip_tokenizer_init skips the initialization
    # of tokenizer and detokenizer. The generated output is expected to contain
    # token ids.
    llm = LLM(
        model=model,
        skip_tokenizer_init=True,
        enforce_eager=True,
    )
    sampling_params = SamplingParams(prompt_logprobs=True, detokenize=True)

    with pytest.raises(ValueError, match="`skip_tokenizer_init=True`"):
        llm.generate("abc", sampling_params)

    outputs = llm.generate(
        {"prompt_token_ids": [1, 2, 3]}, sampling_params=sampling_params
    )
    assert len(outputs) > 0
    completions = outputs[0].outputs
    assert len(completions) > 0
    assert completions[0].text == ""
    assert completions[0].token_ids
