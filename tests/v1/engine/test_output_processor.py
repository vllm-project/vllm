# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
import math
import time
from unittest.mock import MagicMock, Mock

import numpy as np
import prometheus_client
import pytest
import torch
from tokenizers import Tokenizer, decoders, models
from transformers import AutoTokenizer, TokenizersBackend

from tests.v1.engine.utils import (
    NUM_PROMPT_LOGPROBS_UNDER_TEST,
    NUM_SAMPLE_LOGPROBS_UNDER_TEST,
    STOP_STRINGS,
    DummyOutputProcessorTestVectors,
    MockEngineCore,
)
from vllm import PoolingParams
from vllm.config.watermarking import WatermarkConfig
from vllm.exceptions import RetryableRequestError, VLLMValidationError
from vllm.logprobs import FlatLogprobs, Logprob, PromptLogprobs, SampleLogprobs
from vllm.lora.request import LoRARequest
from vllm.outputs import (
    CompletionOutput,
    PoolingRequestOutput,
    RequestError,
    RequestOutput,
    SamplingMask,
    WeightVersionSpan,
)
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.tokenizers import TokenizerLike
from vllm.v1.engine import (
    EngineCoreEvent,
    EngineCoreEventType,
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequest,
    FinishReason,
)
from vllm.v1.engine.output_processor import (
    OutputProcessor,
    RequestOutputCollector,
    RequestState,
    StreamingInputOutputCollector,
)
from vllm.v1.engine.parallel_sampling import ParentRequest
from vllm.v1.metrics.loggers import PrometheusStatLogger
from vllm.v1.metrics.prometheus import unregister_vllm_metrics
from vllm.v1.metrics.spec_decode import SpecDecodeOutputStats
from vllm.v1.metrics.stats import (
    IterationStats,
    PrefillStats,
    RequestStateStats,
    SchedulerStats,
)
from vllm.v1.outputs import LogprobsLists, SamplingMaskLists


@pytest.mark.parametrize("flat_logprobs", [False, True])
def test_delta_output_without_new_tokens_returns_empty_logprobs(
    flat_logprobs: bool,
) -> None:
    accumulated = FlatLogprobs() if flat_logprobs else []
    accumulated.append({1: Logprob(logprob=-0.5, rank=1)})

    state = RequestState.__new__(RequestState)
    state.detokenizer = MagicMock()
    state.detokenizer.get_next_output_text.return_value = ""
    state.logprobs_processor = MagicMock()
    state.logprobs_processor.logprobs = accumulated
    state.logprobs_processor.cumulative_logprob = -0.5
    state.output_kind = RequestOutputKind.DELTA
    state.request_index = 0
    state.sampling_mask_chunks = []
    state.routed_experts_chunks = []
    state.aux_objects = None
    state.spec_decode_metrics = None

    output = state._new_completion_output([], None, None)

    assert isinstance(output.logprobs, FlatLogprobs if flat_logprobs else list)
    assert len(output.logprobs) == 0


def test_completion_output_preserves_each_sampling_mask_position() -> None:
    state = RequestState.__new__(RequestState)
    state.detokenizer = MagicMock()
    state.detokenizer.get_next_output_text.return_value = ""
    state.logprobs_processor = MagicMock()
    state.logprobs_processor.logprobs = None
    state.logprobs_processor.cumulative_logprob = None
    state.output_kind = RequestOutputKind.DELTA
    state.request_index = 0
    state.sampling_mask_chunks = [
        SamplingMaskLists(
            token_ids=np.array([10, 11, 20]),
            offsets=np.array([0, 2, 3]),
        ),
        SamplingMaskLists(token_ids=np.array([30, 31, 32])),
    ]
    state.routed_experts_chunks = []
    state.aux_objects = None
    state.spec_decode_metrics = None
    state.weight_version_starts = []

    output = state._new_completion_output([1, 2, 3], FinishReason.LENGTH, None)

    assert output.sampling_mask is not None
    assert output.sampling_mask.token_ids == [[10, 11], [20], [30, 31, 32]]


def _ref_convert_id_to_token(
    tokenizer: TokenizerLike,
    token_id: int,
) -> str:
    """Reference impl of logprobs detokenization.

    Args:
      tokenizer: tokenizer used by the model under test
      token_id: convert this token id

    Returns:
      String representation of input token id

    """
    return tokenizer.decode([token_id]) or ""


@pytest.mark.parametrize(
    "request_output_kind", [RequestOutputKind.DELTA, RequestOutputKind.FINAL_ONLY]
)
@pytest.mark.parametrize("stream_interval", [1, 5, 10])
def test_incremental_detokenization(
    request_output_kind: RequestOutputKind,
    stream_interval: int,
    dummy_test_vectors,
):
    output_processor = OutputProcessor(
        dummy_test_vectors.tokenizer,
        collect_stats=False,
        stream_interval=stream_interval,
    )

    # Make N requests.
    requests = [
        EngineCoreRequest(
            request_id=f"request-{idx}-int",
            external_req_id=f"request-{idx}",
            prompt_token_ids=prompt_tokens,
            mm_features=None,
            arrival_time=0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            sampling_params=SamplingParams(
                skip_special_tokens=False,
                spaces_between_special_tokens=False,
                output_kind=request_output_kind,
                stop=[],
                include_stop_str_in_output=False,
            ),
            pooling_params=None,
        )
        for idx, prompt_tokens in enumerate(dummy_test_vectors.prompt_tokens)
    ]

    engine_core = MockEngineCore(
        tokens_list=dummy_test_vectors.generation_tokens,
        prompts_list=dummy_test_vectors.prompt_tokens,
        request_ids=[req.request_id for req in requests],
    )

    # Add requests to the detokenizer.
    for request, prompt in zip(requests, dummy_test_vectors.prompt_strings):
        output_processor.add_request(request, prompt)

    gen_strings = {}
    gen_tokens: dict[str, list] = {}
    while True:
        # Mock output from the EngineCore.
        outputs = engine_core.get_outputs()
        if len(outputs) == 0:
            break

        # Step the Detokenizer.
        processed_outputs = output_processor.process_outputs(outputs)
        request_outputs = processed_outputs.request_outputs
        requests_to_abort = processed_outputs.reqs_to_abort
        assert len(requests_to_abort) == 0

        # Update tracking.
        for request_output in request_outputs:
            request_id = request_output.request_id
            assert isinstance(request_output.outputs, list)
            new_text = request_output.outputs[0].text
            new_tokens = request_output.outputs[0].token_ids
            if request_id not in gen_strings:
                gen_strings[request_id] = new_text
                gen_tokens[request_id] = new_tokens
                if request_output_kind == RequestOutputKind.DELTA:
                    assert len(new_tokens) == 1, f"{len(new_tokens)=}"
            else:
                gen_strings[request_id] += new_text
                gen_tokens[request_id].extend(new_tokens)
                if (
                    request_output_kind == RequestOutputKind.DELTA
                    and not request_output.finished
                ):
                    assert len(new_tokens) >= stream_interval, (
                        f"{len(new_tokens)=}, {stream_interval=}"
                    )

    # Confirmed tracked values matches what we expected.
    for idx, (ref_gen_str, ref_gen_toks) in enumerate(
        zip(dummy_test_vectors.generation_strings, dummy_test_vectors.generation_tokens)
    ):
        gen_str = gen_strings[f"request-{idx}"]
        gen_toks = gen_tokens[f"request-{idx}"]

        assert gen_str == ref_gen_str, f"{gen_str=}, {ref_gen_str=}"
        assert gen_toks == ref_gen_toks, f"{gen_toks=}, {ref_gen_toks=}"

    assert output_processor.get_num_unfinished_requests() == 0
    assert not output_processor.has_unfinished_requests()


def test_request_lists_are_untracked():
    """A request's prompt and output token lists live as long as the request
    and grow with it, so they are hidden from the cyclic GC."""
    output_processor = OutputProcessor(tokenizer=None, collect_stats=False)
    prompt_tokens = [1, 2, 3, 4]
    request = EngineCoreRequest(
        request_id="request-0-int",
        external_req_id="request-0",
        prompt_token_ids=prompt_tokens,
        mm_features=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        sampling_params=SamplingParams(detokenize=False),
        pooling_params=None,
    )
    output_processor.add_request(request, prompt=None)
    state = output_processor.request_states["request-0-int"]
    output_processor.process_outputs(
        [EngineCoreOutput(request_id="request-0-int", new_token_ids=[42])]
    )

    assert state.prompt_token_ids is prompt_tokens
    assert not gc.is_tracked(prompt_tokens)
    assert state.detokenizer is not None
    assert state.detokenizer.token_ids == [42]
    assert not gc.is_tracked(state.detokenizer.token_ids)


@pytest.mark.parametrize("do_remote_prefill", [True, False])
def test_remote_prefill_cached_tokens_override(do_remote_prefill: bool):
    """P/D disaggregation: num_cached_tokens should report the P worker's
    cache hits (passed via kv_transfer_params) instead of the local count,
    which sees the KVs pulled from the remote prefill as a ~100% hit.
    """
    output_processor = OutputProcessor(tokenizer=None, collect_stats=False)

    prompt_tokens = [1, 2, 3, 4, 5, 6, 7, 8]
    kv_transfer_params = {
        "do_remote_prefill": do_remote_prefill,
        "remote_prefill_cached_tokens": 5,
    }
    request = EngineCoreRequest(
        request_id="request-0-int",
        external_req_id="request-0",
        prompt_token_ids=prompt_tokens,
        mm_features=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        sampling_params=SamplingParams(
            detokenize=False,
            extra_args={"kv_transfer_params": kv_transfer_params},
        ),
        pooling_params=None,
    )
    output_processor.add_request(request, prompt=None)

    prefill_stats = PrefillStats()
    prefill_stats.set(
        num_prompt_tokens=len(prompt_tokens),
        num_local_cached_tokens=0,
        num_external_cached_tokens=len(prompt_tokens) - 1,
    )
    processed = output_processor.process_outputs(
        [
            EngineCoreOutput(
                request_id="request-0-int",
                new_token_ids=[42],
                prefill_stats=prefill_stats,
            )
        ]
    )
    request_output = processed.request_outputs[0]
    if do_remote_prefill:
        assert request_output.num_cached_tokens == 5
    else:
        assert request_output.num_cached_tokens == len(prompt_tokens) - 1


def test_request_stream_interval_raises_but_not_below_engine_default(
    dummy_test_vectors,
):
    """A per-request stream_interval can raise the interval above the engine
    default but not below it (values under the default clamp up), without
    altering the generated text."""
    engine_stream_interval = 5
    # Request 0 (below the default) clamps up to 5; request 1 raises it to 10.
    request_stream_intervals = [1, 10]
    output_processor = OutputProcessor(
        dummy_test_vectors.tokenizer,
        collect_stats=False,
        stream_interval=engine_stream_interval,
    )

    requests = [
        EngineCoreRequest(
            request_id=f"request-{idx}-int",
            external_req_id=f"request-{idx}",
            prompt_token_ids=prompt_tokens,
            mm_features=None,
            arrival_time=0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            sampling_params=SamplingParams(
                skip_special_tokens=False,
                spaces_between_special_tokens=False,
                output_kind=RequestOutputKind.DELTA,
                stop=[],
                include_stop_str_in_output=False,
                stream_interval=request_stream_intervals[idx],
            ),
            pooling_params=None,
        )
        for idx, prompt_tokens in enumerate(
            dummy_test_vectors.prompt_tokens[: len(request_stream_intervals)]
        )
    ]

    num_requests = len(requests)
    engine_core = MockEngineCore(
        tokens_list=dummy_test_vectors.generation_tokens[:num_requests],
        prompts_list=dummy_test_vectors.prompt_tokens[:num_requests],
        request_ids=[req.request_id for req in requests],
    )

    for request, prompt in zip(requests, dummy_test_vectors.prompt_strings):
        output_processor.add_request(request, prompt)

    gen_strings: dict[str, str] = {}
    gen_tokens: dict[str, list[int]] = {}
    while outputs := engine_core.get_outputs():
        for request_output in output_processor.process_outputs(outputs).request_outputs:
            request_id = request_output.request_id
            assert isinstance(request_output.outputs, list)
            new_tokens = request_output.outputs[0].token_ids
            if request_id not in gen_strings:
                gen_strings[request_id] = request_output.outputs[0].text
                gen_tokens[request_id] = list(new_tokens)
                assert len(new_tokens) == 1, f"{len(new_tokens)=}"
                continue
            gen_strings[request_id] += request_output.outputs[0].text
            gen_tokens[request_id].extend(new_tokens)
            if not request_output.finished:
                requested = request_stream_intervals[int(request_id.split("-")[1])]
                interval = max(requested, engine_stream_interval)
                assert len(new_tokens) == interval, f"{len(new_tokens)=}, {interval=}"

    for idx in range(num_requests):
        request_id = f"request-{idx}"
        assert gen_strings[request_id] == dummy_test_vectors.generation_strings[idx]
        assert gen_tokens[request_id] == dummy_test_vectors.generation_tokens[idx]

    assert not output_processor.has_unfinished_requests()


def _validate_logprobs(
    gen_tokens: dict[str, list[int]],
    gen_logprobs: dict[str, SampleLogprobs | None],
    gen_prompt_logprobs: dict[str, PromptLogprobs | None],
    gen_cumulative_logprob: dict[str, float],
    dtv: DummyOutputProcessorTestVectors,
    request_id_list: list[str],
    num_sample_logprobs: int | None,
    num_prompt_logprobs: int | None,
) -> None:
    for req_idx, req_id in enumerate(request_id_list):
        new_tokens = gen_tokens[req_id]
        logprobs = gen_logprobs[req_id]
        prompt_logprobs = gen_prompt_logprobs[req_id]
        cumulative_logprob = gen_cumulative_logprob[req_id]
        prompt_token_ids = dtv.prompt_tokens[req_idx]
        ref_logprobs = dtv.generation_logprobs[req_idx]
        ref_prompt_logprobs = dtv.prompt_logprobs[req_idx]
        if num_sample_logprobs is not None:
            # Validate sample logprobs
            assert logprobs is not None, (
                f"Request {req_id} requires sample"
                " logprobs but sample logprobs are"
                " None."
            )
            # Require num sampled tokens to match num
            # sampled logprobs - especially important
            # to check since the detokenizer can cause
            # a request to finish early due to a stop
            # string being hit
            num_new_tokens = len(new_tokens)
            len_sample_logprobs = len(logprobs)
            assert num_new_tokens == len_sample_logprobs, (
                f"Request {req_id} has {num_new_tokens}"
                " completion tokens but has"
                f" {len_sample_logprobs} sample logprobs."
            )
            ref_cumulative_logprob = 0.0
            for idx, (sampled_token, pos_logprob_dict) in enumerate(
                zip(new_tokens, logprobs)
            ):
                # Break out the reference log probability value &
                # logprob token id tensors associated with this
                # position in the completion. Also break out the
                # sampled token ranks
                (ref_pos_logprob_toks, ref_pos_logprob_vals, ref_sampled_token_rank) = (
                    ref_logprobs[idx]
                )
                assert pos_logprob_dict is not None
                # For each position in the completion sequence,
                # ensure the actual sampled token is among the
                # logprobs
                assert sampled_token in pos_logprob_dict, (
                    f"Sampled token {sampled_token} not"
                    f" present in logprob at index {idx}"
                )

                # Validate number of sample logprobs
                num_lp_toks = len(pos_logprob_dict)
                assert (
                    num_lp_toks == num_sample_logprobs
                    or num_lp_toks == num_sample_logprobs + 1
                ), (
                    "Valid numbers of sample logprobs are"
                    f" {num_sample_logprobs} or"
                    f" {num_sample_logprobs + 1} but"
                    f" {num_lp_toks} logprobs found at"
                    f" position {idx}. Logprobs dict:"
                    f" {pos_logprob_dict}"
                )

                # Validate sampled token logprob rank
                smp_lp = pos_logprob_dict[sampled_token]
                smp_lp_rank = smp_lp.rank
                assert ref_sampled_token_rank == smp_lp_rank, (
                    "Sampled token logprob rank"
                    f" {smp_lp_rank} does not match"
                    " correct value"
                    f" {ref_sampled_token_rank}"
                    f" in Logprob {smp_lp}"
                )

                # Validate that the logprob processor yields
                # the correct log probabilities and valid
                # rankings
                rank_one_appears = False
                for jdx in range(1, len(ref_pos_logprob_toks)):
                    # Iterate over the (logprob val,logprob tok id)
                    # pairs expected by the test fixture at this
                    # position in the completion.
                    ref_lp_val = ref_pos_logprob_vals[jdx]
                    ref_tok_id = ref_pos_logprob_toks[jdx]
                    assert ref_tok_id in pos_logprob_dict, (
                        f"Expected token {ref_tok_id} to be"
                        f" in logprob dict but it is not."
                    )

                    # Extract actually-generated logprob
                    # info
                    lp = pos_logprob_dict[ref_tok_id]
                    lp_val = lp.logprob
                    lp_rank = lp.rank
                    assert lp_rank is not None

                    # A "top" (rank 1) logprob must be
                    # present
                    rank_one_appears = True if lp_rank == 1 else rank_one_appears

                    # Rank must be >= 1
                    assert lp_rank >= 1, (
                        f"Logprob {lp} has invalid"
                        f" rank {lp_rank} < 1."
                        f" Logprob dict: {pos_logprob_dict}"
                    )

                    # Validate log probability
                    assert math.isclose(lp_val, ref_lp_val), (
                        f"Token id {ref_tok_id} appears in logprobs dict"
                        f" at position {idx} in completion with log"
                        f" probability {lp_val} but {ref_lp_val} was"
                        f" expected. Logprob: {lp}"
                    )

                assert rank_one_appears, (
                    f"No Logprob has rank 1"
                    " in the following Logprob"
                    f" dict: {pos_logprob_dict}"
                )

                # Validate logprobs detokenization
                for lp_tok in pos_logprob_dict:
                    # Confirm that sample logprob decoded token matches
                    # the logprob token id at this sequence position
                    decoded_token = pos_logprob_dict[lp_tok].decoded_token
                    assert decoded_token is not None
                    ref_decoded_token = _ref_convert_id_to_token(dtv.tokenizer, lp_tok)

                    # With UTF-8 correction logic, tokens ending with "�"
                    # (incomplete byte sequences) are corrected to either
                    # empty string or proper UTF-8 characters
                    if ref_decoded_token.endswith("�"):
                        # Token needs UTF-8 correction
                        assert not decoded_token.endswith("�"), (
                            f"Sampled logprob token id {lp_tok} decodes to"
                            f" '{ref_decoded_token}' (ends with replacement char)"
                            f" but corrected decoded token '{decoded_token}'"
                            f" still ends with replacement char"
                            f" (at position {idx}). UTF-8 correction should"
                            f" have removed it."
                        )
                    else:
                        # No correction needed, should match exactly
                        assert decoded_token == ref_decoded_token, (
                            f"Sampled logprob token id {lp_tok} decodes to"
                            f" {ref_decoded_token} but Logprob decoded"
                            f" token is {decoded_token} instead"
                            f" (at position {idx})"
                        )

                ref_cumulative_logprob += pos_logprob_dict[sampled_token].logprob
            # Assert that cumulative logprobs are correct
            assert math.isclose(cumulative_logprob, ref_cumulative_logprob)
        else:
            # Sample logprobs disabled for this request
            assert logprobs is None
            assert cumulative_logprob is None

        if num_prompt_logprobs is not None:
            # Validate prompt logprobs
            assert prompt_logprobs is not None, (
                f"Request {req_id} requires prompt"
                " logprobs but prompt logprobs are"
                " None."
            )
            # Require num prompt tokens to match num
            # prompt logprobs
            num_prompt_tokens = len(prompt_token_ids)
            len_prompt_logprobs = len(prompt_logprobs)
            assert num_prompt_tokens == len_prompt_logprobs, (
                f"Request {req_id} has {num_prompt_tokens}"
                " prompt tokens but has"
                f" {len_prompt_logprobs} prompt logprobs."
            )
            # First prompt logprob is None
            first_plp_dict = prompt_logprobs[0]
            assert first_plp_dict is None, (
                f"Request {req_id} first prompt logprob"
                f" should be None but has following value"
                f" instead: {first_plp_dict}"
            )
            # Break out the reference prompt log prob value &
            # logprob token id matrices for the whole prompt.
            # Also break out the prompt token rank vector
            (
                ref_prompt_logprob_toks,
                ref_prompt_logprob_vals,
                ref_prompt_token_ranks,
                *_,
            ) = ref_prompt_logprobs
            for idx, (prompt_token, pos_logprob_dict) in enumerate(
                zip(prompt_token_ids[1:], prompt_logprobs[1:])
            ):
                # Break out the reference prompt log prob value
                # vector, prompt logprob token id vector, and
                # prompt token rank at the current position.
                (
                    ref_pos_prompt_logprob_toks,
                    ref_pos_prompt_logprob_vals,
                    ref_pos_prompt_token_rank,
                ) = (
                    ref_prompt_logprob_toks[idx, :],
                    ref_prompt_logprob_vals[idx, :],
                    ref_prompt_token_ranks[idx],
                )
                assert pos_logprob_dict is not None

                # For each position in the prompt sequence,
                # ensure the actual prompt token is among the
                # logprobs
                assert prompt_token in pos_logprob_dict, (
                    f"Prompt token {prompt_token} not present in logprob at index {idx}"
                )
                # Validate number of prompt logprobs
                num_plp_toks = len(pos_logprob_dict)
                assert (
                    num_plp_toks == num_prompt_logprobs
                    or num_plp_toks == num_prompt_logprobs + 1
                ), (
                    "Valid numbers of prompt logprobs are"
                    f" {num_prompt_logprobs} or"
                    f" {num_prompt_logprobs + 1} but"
                    f" {num_plp_toks} logprobs found at"
                    f" position {idx}. Logprobs dict:"
                    f" {pos_logprob_dict}"
                )

                # Validate prompt token logprob rank
                prmpt_tok_lp = pos_logprob_dict[prompt_token]
                prmpt_tok_lp_rank = prmpt_tok_lp.rank
                ref_prmpt_tok_lp_rank = ref_pos_prompt_token_rank
                assert ref_prmpt_tok_lp_rank == prmpt_tok_lp_rank, (
                    "Prompt token logprob rank"
                    f" {prmpt_tok_lp_rank} does not match"
                    " correct value"
                    f" {ref_prmpt_tok_lp_rank}"
                    f" in Logprob {prmpt_tok_lp}"
                )

                # Validate that the logprob processor yields
                # the correct prompt log probs and valid
                # rankings
                rank_one_appears = False
                for jdx in range(1, len(ref_pos_prompt_logprob_toks)):
                    # Iterate over the (logprob val,logprob tok id)
                    # pairs expected by the test fixture at this
                    # position in the completion.
                    ref_plp_val = float(ref_pos_prompt_logprob_vals[jdx])
                    ref_tok_id = int(ref_pos_prompt_logprob_toks[jdx])
                    assert ref_tok_id in pos_logprob_dict, (
                        f"Expected token {ref_tok_id} to be"
                        f" in logprob dict but it is not."
                    )

                    # Extract actually-generated logprob
                    # info
                    plp = pos_logprob_dict[ref_tok_id]
                    plp_val = plp.logprob
                    plp_rank = plp.rank
                    assert plp_rank is not None

                    # A "top" (rank 1) logprob must be
                    # present
                    rank_one_appears = True if plp_rank == 1 else rank_one_appears

                    # Rank must be >= 1
                    assert plp_rank >= 1, (
                        f"Logprob {plp} has invalid"
                        f" rank {plp_rank} < 1."
                        f" Logprob dict: {pos_logprob_dict}"
                    )

                    # Validate log probability
                    assert math.isclose(plp_val, ref_plp_val), (
                        f"Token id {ref_tok_id} appears in logprobs dict"
                        f" at position {idx} in completion with log"
                        f" probability {plp_val} but {ref_plp_val} was"
                        f" expected. Logprob: {plp}"
                    )

                assert rank_one_appears, (
                    f"No Logprob has rank 1"
                    " in the following Logprob"
                    f" dict: {pos_logprob_dict}"
                )

                # Validate prompt logprob detokenization
                for plp_tok in pos_logprob_dict:
                    # Confirm that prompt logprob decoded token matches
                    # the logprob token id at this sequence position
                    decoded_token = pos_logprob_dict[plp_tok].decoded_token
                    assert decoded_token is not None
                    ref_decoded_token = _ref_convert_id_to_token(dtv.tokenizer, plp_tok)

                    # With UTF-8 correction logic, tokens ending with "�"
                    # (incomplete byte sequences) are corrected to either
                    # empty string or proper UTF-8 characters
                    if ref_decoded_token.endswith("�"):
                        # Token needs UTF-8 correction
                        assert not decoded_token.endswith("�"), (
                            f"Prompt logprob token id {plp_tok} decodes to"
                            f" '{ref_decoded_token}' (ends with replacement char)"
                            f" but corrected decoded token '{decoded_token}'"
                            f" still ends with replacement char"
                            f" (at position {idx}). UTF-8 correction should"
                            f" have removed it."
                        )
                    else:
                        # No correction needed, should match exactly
                        assert decoded_token == ref_decoded_token, (
                            f"Prompt logprob token id {plp_tok} decodes to"
                            f" {ref_decoded_token} but Logprob decoded"
                            f" token is {decoded_token} instead"
                            f" (at position {idx})"
                        )
        else:
            # Prompt logprobs disabled for this request
            assert prompt_logprobs is None


@pytest.mark.parametrize(
    "request_output_kind", [RequestOutputKind.DELTA, RequestOutputKind.FINAL_ONLY]
)
@pytest.mark.parametrize("num_sample_logprobs", [None, NUM_SAMPLE_LOGPROBS_UNDER_TEST])
@pytest.mark.parametrize("num_prompt_logprobs", [None, NUM_PROMPT_LOGPROBS_UNDER_TEST])
def test_logprobs_processor(
    request_output_kind: RequestOutputKind,
    num_sample_logprobs: int | None,
    num_prompt_logprobs: int | None,
    dummy_test_vectors,
):
    output_processor = OutputProcessor(
        dummy_test_vectors.tokenizer, collect_stats=False
    )

    # Make N requests.
    request_id_list = [
        f"request-{idx}" for idx in range(len(dummy_test_vectors.prompt_strings))
    ]
    requests = [
        EngineCoreRequest(
            request_id=request_id_list[idx] + "-int",
            external_req_id=request_id_list[idx],
            prompt_token_ids=prompt_tokens,
            mm_features=None,
            arrival_time=0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            sampling_params=SamplingParams(
                skip_special_tokens=False,
                spaces_between_special_tokens=False,
                output_kind=request_output_kind,
                stop=[],
                include_stop_str_in_output=False,
                logprobs=num_sample_logprobs,
                prompt_logprobs=num_prompt_logprobs,
            ),
            pooling_params=None,
        )
        for idx, prompt_tokens in enumerate(dummy_test_vectors.prompt_tokens)
    ]

    engine_core = MockEngineCore(
        tokens_list=dummy_test_vectors.generation_tokens,
        prompts_list=dummy_test_vectors.prompt_tokens,
        generated_logprobs_raw=None
        if num_sample_logprobs is None
        else dummy_test_vectors.generation_logprobs,
        prompt_logprobs_raw=None
        if num_prompt_logprobs is None
        else dummy_test_vectors.prompt_logprobs,
        request_ids=[req.request_id for req in requests],
    )

    # Add requests to the detokenizer.
    for request, prompt in zip(requests, dummy_test_vectors.prompt_strings):
        output_processor.add_request(request, prompt)

    gen_tokens: dict[str, list] = {}
    gen_logprobs = {}
    gen_prompt_logprobs = {}
    gen_cumulative_logprobs = {}
    while True:
        # Mock output from the EngineCore.
        outputs = engine_core.get_outputs()
        if len(outputs) == 0:
            break

        # Step the logprobs processor.
        processed_outputs = output_processor.process_outputs(
            outputs, packed_logprobs=engine_core.packed_logprobs
        )
        request_outputs = processed_outputs.request_outputs
        requests_to_abort = processed_outputs.reqs_to_abort
        assert len(requests_to_abort) == 0

        # Update tracking.
        for request_output in request_outputs:
            request_id = request_output.request_id
            assert not isinstance(request_output, PoolingRequestOutput)
            assert isinstance(request_output.outputs, list)
            new_tokens = request_output.outputs[0].token_ids
            prompt_logprobs = request_output.prompt_logprobs
            logprobs = request_output.outputs[0].logprobs
            gen_cumulative_logprobs[request_id] = request_output.outputs[
                0
            ].cumulative_logprob
            if request_id not in gen_logprobs:
                # Start tracking sample and prompt logprobs for this request
                gen_tokens[request_id] = new_tokens
                gen_logprobs[request_id] = logprobs
                gen_prompt_logprobs[request_id] = prompt_logprobs
            else:
                # Extend logprobs tracker
                gen_tokens[request_id].extend(new_tokens)
                lp = gen_logprobs[request_id]
                plp = gen_prompt_logprobs[request_id]
                if lp:
                    lp.extend(logprobs)
                if plp:
                    plp.extend(prompt_logprobs)

    # Confirmed tracked logprobs match what we expect
    _validate_logprobs(
        gen_tokens,
        gen_logprobs,
        gen_prompt_logprobs,
        gen_cumulative_logprobs,
        dummy_test_vectors,
        request_id_list,
        num_sample_logprobs,
        num_prompt_logprobs,
    )

    assert output_processor.get_num_unfinished_requests() == 0
    assert not output_processor.has_unfinished_requests()


@pytest.mark.parametrize(
    "include_stop_str_in_output,stop_token_type,ignore_eos,num_sample_logprobs",
    [
        (False, "stop_token_ids", False, None),
        (True, "stop_token_ids", False, None),
        (False, "stop_token_ids", False, NUM_SAMPLE_LOGPROBS_UNDER_TEST),
        (True, "stop_token_ids", False, NUM_SAMPLE_LOGPROBS_UNDER_TEST),
        (False, "eos_token_id", False, None),
        (True, "eos_token_id", False, None),
        (False, "eos_token_id", True, None),
    ],
)
def test_stop_token(
    include_stop_str_in_output: bool,
    num_sample_logprobs: int | None,
    stop_token_type: str,
    ignore_eos: bool,
    dummy_test_vectors,
):
    """Test output processor EOS/stop token handling.

    Send mock engine core request to mock engine core and pass core outputs
    to output processor. Validate output processor tokens, text and
    (if enabled) sample logprobs. Batch-size one.

    The test emulates a scenario where a model outputs text tokens followed
    by two identical control tokens:
    <token><token>...<token><control><control>

    If EOS is under test, the control tokens are EOS; otherwise, they are
    some other token id.

    Test behavior:

    * If EOS is under test and `ignore_eos=True`, the detokenized string
      should be <token><token>...<token><control><control> and the finish
      reason should be "length" (i.e. no stop occurs)

    * else, if `include_stop_str_in_output==True`, the detokenized
      string should be <token><token>...<token><control> and the finish
      reason should be "stop" (i.e. first control token causes stop
      and is represented in output text)

    * else, the detokenized string should be
      <token><token>...<token> and the finish reason should be "stop"
      (i.e. first control token causes stop but is not represented
      in output text.)

    Note: some test details are tuned for meta-llama/Llama-3.2-1B,
    another model should work only if the test is modified.

    Args:
        include_stop_str_in_output: stop token str appears in output text
        num_sample_logprobs: number of sample logprobs (`None` for no logprobs)
        stop_token_type: "eos_token_id" for EOS, "stop_token_ids" for stop token
        ignore_eos: if True, EOS stops are disabled
        dummy_test_vectors: dummy engine core outputs and other data structures

    """
    model_id = dummy_test_vectors.tokenizer.name_or_path
    if model_id != "meta-llama/Llama-3.2-1B":
        raise AssertionError(
            f"Test requires meta-llama/Llama-3.2-1B but {model_id} is in use."
        )
    do_logprobs = num_sample_logprobs is not None
    # EOS under test; if False, stop_token_ids under test
    is_eos_test = stop_token_type == "eos_token_id"
    # EOS under test but ignore_eos enabled
    is_eos_ignore_test = is_eos_test and ignore_eos
    eos_token_id = (
        dummy_test_vectors.tokenizer.eos_token_id if is_eos_test else None
    )  # '<|end_of_text|>'
    stop_token_ids = [128009] if not is_eos_test else None  # '<|eot_id|>'

    output_processor = OutputProcessor(
        dummy_test_vectors.tokenizer, collect_stats=False
    )
    # Dummy engine core outputs, with control tokens suffixed to test stops
    suffix_token = [eos_token_id] if is_eos_test else stop_token_ids
    assert suffix_token is not None and isinstance(suffix_token[0], int)
    generation_string = dummy_test_vectors.generation_strings[0]
    generation_tokens = dummy_test_vectors.generation_tokens[0] + 2 * suffix_token
    if do_logprobs:
        generation_logprobs = dummy_test_vectors.generation_logprobs[0] + 2 * [
            dummy_test_vectors.generation_logprobs[0][-1]
        ]
    prompt_string = dummy_test_vectors.prompt_strings[0]
    prompt_tokens = dummy_test_vectors.prompt_tokens[0]

    sampling_params = SamplingParams(
        skip_special_tokens=False,
        spaces_between_special_tokens=False,
        output_kind=RequestOutputKind.DELTA,
        stop=[],
        stop_token_ids=stop_token_ids,
        include_stop_str_in_output=include_stop_str_in_output,
        logprobs=num_sample_logprobs,
        prompt_logprobs=None,
        ignore_eos=ignore_eos,
    )
    sampling_params.update_from_generation_config({}, eos_token_id)

    # Make request.
    request_id = "request-0"
    request = EngineCoreRequest(
        request_id=request_id,
        external_req_id=request_id + "-ext",
        prompt_token_ids=prompt_tokens,
        mm_features=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        sampling_params=sampling_params,
        pooling_params=None,
    )

    engine_core = MockEngineCore(
        tokens_list=[generation_tokens],
        prompts_list=dummy_test_vectors.prompt_tokens,
        generated_logprobs_raw=[generation_logprobs] if do_logprobs else None,
        prompt_logprobs_raw=None,
        eos_token_id=sampling_params.eos_token_id,
        stop_token_ids=sampling_params.stop_token_ids,
        request_ids=[request.request_id],
    )

    # Add request to the detokenizer.
    output_processor.add_request(request, prompt_string)

    # Loop over engine core steps; run output processor
    gen_string = ""
    gen_tokens: list[int] = []
    gen_logprobs: list = []
    while True:
        # Mock output from the EngineCore.
        outputs = engine_core.get_outputs()
        if len(outputs) == 0:
            break

        # Step the Detokenizer.
        processed_outputs = output_processor.process_outputs(
            outputs, packed_logprobs=engine_core.packed_logprobs
        )
        request_outputs = processed_outputs.request_outputs
        assert len(request_outputs) == 1
        # Stop token does not rely on abort
        assert not processed_outputs.reqs_to_abort

        # Update tracking.
        request_output = request_outputs[0]
        assert isinstance(request_output.outputs, list)
        if request_output.finished:
            finish_reason = "length" if is_eos_ignore_test else "stop"
            assert request_output.outputs[0].finish_reason == finish_reason

        gen_string += request_output.outputs[0].text
        gen_tokens.extend(request_output.outputs[0].token_ids)
        if do_logprobs:
            gen_logprobs.extend(request_output.outputs[0].logprobs)

    # Validate generated text
    control_token = "<|end_of_text|>" if is_eos_test else "<|eot_id|>"
    if is_eos_ignore_test:
        # Length-based stop; expect full string
        ref_str = generation_string + 2 * control_token
    elif include_stop_str_in_output:
        # Stop token triggered; include in output
        ref_str = generation_string + control_token
    else:
        # Stop token triggered but not in output
        ref_str = generation_string
    assert gen_string == ref_str, f"{gen_string=}, {ref_str=}"

    if do_logprobs:
        # Validate number of sample logprobs
        num_tokens = len(gen_tokens)
        num_logprobs = len(gen_logprobs)
        assert num_tokens == num_logprobs, (
            f"Token count ({num_tokens}) != logprobs count ({num_logprobs})"
        )

    # Check requests are finished
    assert output_processor.get_num_unfinished_requests() == 0
    assert not output_processor.has_unfinished_requests()


@pytest.mark.parametrize("include_stop_str_in_output", [True, False])
@pytest.mark.parametrize("num_sample_logprobs", [None, NUM_SAMPLE_LOGPROBS_UNDER_TEST])
def test_stop_string(
    include_stop_str_in_output: bool,
    num_sample_logprobs: int | None,
    dummy_test_vectors,
):
    output_processor = OutputProcessor(
        dummy_test_vectors.tokenizer, collect_stats=False
    )

    # Make N requests.
    request_id_list = [
        f"request-{idx}" for idx in range(len(dummy_test_vectors.prompt_strings))
    ]
    requests = [
        EngineCoreRequest(
            request_id=request_id_list[idx] + "-int",
            external_req_id=request_id_list[idx],
            prompt_token_ids=prompt_tokens,
            mm_features=None,
            arrival_time=0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            sampling_params=SamplingParams(
                skip_special_tokens=False,
                spaces_between_special_tokens=False,
                output_kind=RequestOutputKind.DELTA,
                stop=STOP_STRINGS,
                include_stop_str_in_output=include_stop_str_in_output,
                logprobs=num_sample_logprobs,
                prompt_logprobs=None,
            ),
            pooling_params=None,
        )
        for idx, prompt_tokens in enumerate(dummy_test_vectors.prompt_tokens)
    ]

    engine_core = MockEngineCore(
        tokens_list=dummy_test_vectors.generation_tokens,
        prompts_list=dummy_test_vectors.prompt_tokens,
        generated_logprobs_raw=dummy_test_vectors.generation_logprobs
        if num_sample_logprobs
        else None,
        prompt_logprobs_raw=None,
        request_ids=[req.request_id for req in requests],
    )

    # Add requests to the detokenizer.
    for request, prompt in zip(requests, dummy_test_vectors.prompt_strings):
        output_processor.add_request(request, prompt)

    gen_strings = {}
    gen_tokens: dict[str, list] = {}
    gen_logprobs = {}
    gen_prompt_logprobs = {}
    gen_cumulative_logprobs = {}
    aborted = []
    while True:
        # Mock output from the EngineCore.
        outputs = engine_core.get_outputs()
        if len(outputs) == 0:
            break

        # Step the Detokenizer.
        processed_outputs = output_processor.process_outputs(
            outputs, packed_logprobs=engine_core.packed_logprobs
        )
        request_outputs = processed_outputs.request_outputs
        requests_to_abort = processed_outputs.reqs_to_abort
        for request_output in request_outputs:
            # If aborted, we should not get a request output.
            assert request_output.request_id not in aborted
        aborted.extend(requests_to_abort)

        # Update tracking.
        for request_output in request_outputs:
            assert not isinstance(request_output, PoolingRequestOutput)
            assert isinstance(request_output.outputs, list)
            if request_output.finished:
                assert request_output.outputs[0].finish_reason == "stop"

            request_id = request_output.request_id
            new_text = request_output.outputs[0].text
            new_tokens = request_output.outputs[0].token_ids
            prompt_logprobs = request_output.prompt_logprobs
            logprobs = request_output.outputs[0].logprobs
            gen_cumulative_logprobs[request_id] = request_output.outputs[
                0
            ].cumulative_logprob
            if request_id not in gen_strings:
                gen_strings[request_id] = new_text
                gen_tokens[request_id] = new_tokens
                gen_logprobs[request_id] = logprobs
                gen_prompt_logprobs[request_id] = prompt_logprobs
            else:
                gen_strings[request_id] += new_text
                gen_tokens[request_id].extend(new_tokens)
                lp = gen_logprobs[request_id]
                plp = gen_prompt_logprobs[request_id]
                if lp:
                    lp.extend(logprobs)
                if plp:
                    plp.extend(prompt_logprobs)

    # Confirmed tracked values matches what we expected.
    for idx, (ref_gen_str, stop_str) in enumerate(
        zip(dummy_test_vectors.generation_strings, STOP_STRINGS)
    ):
        # Request should be aborted (check internal ID in abort list).
        internal_request_id = f"request-{idx}-int"
        assert internal_request_id in aborted

        # Use external ID for collecting outputs
        request_id = f"request-{idx}"

        # Collected values that were generated.
        gen_str = gen_strings[request_id]

        # Construct reference strings.
        stop_str_idx = ref_gen_str.find(stop_str)
        ref_str_exc_stop = ref_gen_str[:stop_str_idx]
        ref_str_inc_stop = ref_gen_str[:stop_str_idx] + stop_str

        if include_stop_str_in_output:
            assert gen_str == ref_str_inc_stop, f"{gen_str=}, {ref_str_inc_stop=}"
        else:
            assert gen_str == ref_str_exc_stop, f"{gen_str=}, {ref_str_exc_stop=}"

    # Confirmed tracked logprobs match what we expect
    _validate_logprobs(
        gen_tokens,
        gen_logprobs,
        gen_prompt_logprobs,
        gen_cumulative_logprobs,
        dummy_test_vectors,
        request_id_list,
        num_sample_logprobs,
        None,
    )

    assert output_processor.get_num_unfinished_requests() == 0
    assert not output_processor.has_unfinished_requests()


def test_iteration_stats(dummy_test_vectors):
    output_processor = OutputProcessor(dummy_test_vectors.tokenizer, collect_stats=True)
    engine_core_timestamp = time.monotonic()

    # Make N requests.
    requests = [
        EngineCoreRequest(
            request_id=f"request-{idx}",
            external_req_id=f"request-{idx}-ext",
            prompt_token_ids=prompt_tokens,
            mm_features=None,
            arrival_time=0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            sampling_params=SamplingParams(),
            pooling_params=None,
        )
        for idx, prompt_tokens in enumerate(dummy_test_vectors.prompt_tokens)
    ]

    engine_core = MockEngineCore(
        dummy_test_vectors.generation_tokens,
        dummy_test_vectors.prompt_tokens,
        request_ids=[req.request_id for req in requests],
    )

    # Add all requests except one to the OutputProcessor.
    num_active = len(dummy_test_vectors.generation_tokens) - 1
    for request in requests[:num_active]:
        output_processor.add_request(request, None)
    inactive_request = requests[num_active]

    # First iteration has 2 prefills.
    outputs = engine_core.get_outputs(num_active)
    iteration_stats = IterationStats()
    first_outputs = output_processor.process_outputs(
        outputs, engine_core_timestamp, iteration_stats
    ).request_outputs
    total_prompt_tokens = sum(
        [
            len(prompt_tokens)
            for prompt_tokens in dummy_test_vectors.prompt_tokens[:num_active]
        ]
    )

    assert iteration_stats.num_prompt_tokens == total_prompt_tokens
    assert iteration_stats.num_generation_tokens == num_active

    # Just decodes in this step.
    outputs = engine_core.get_outputs(num_active)
    iteration_stats = IterationStats()
    next_outputs = output_processor.process_outputs(
        outputs, engine_core_timestamp + 1.0, iteration_stats
    ).request_outputs

    assert len(first_outputs) == len(next_outputs) == num_active
    for first, next_output in zip(first_outputs, next_outputs, strict=True):
        assert isinstance(first, RequestOutput)
        assert isinstance(next_output, RequestOutput)
        assert first.metrics is not None
        assert next_output.metrics is not None
        assert first.metrics.last_token_ts == engine_core_timestamp
        assert next_output.metrics.last_token_ts == engine_core_timestamp + 1.0
    engine_core_timestamp += 1.0

    assert iteration_stats.num_prompt_tokens == 0
    assert iteration_stats.num_generation_tokens == num_active

    # Add a new request - prefill and 2 decodes in this step.
    output_processor.add_request(inactive_request, None)
    num_active += 1
    outputs = engine_core.get_outputs(num_active)
    iteration_stats = IterationStats()
    output_processor.process_outputs(outputs, engine_core_timestamp, iteration_stats)
    total_prompt_tokens = len(dummy_test_vectors.prompt_tokens[num_active - 1])

    assert iteration_stats.num_prompt_tokens == total_prompt_tokens
    assert iteration_stats.num_generation_tokens == num_active

    # Just decodes in this step.
    outputs = engine_core.get_outputs(num_active)
    iteration_stats = IterationStats()
    output_processor.process_outputs(outputs, engine_core_timestamp, iteration_stats)

    assert iteration_stats.num_prompt_tokens == 0
    assert iteration_stats.num_generation_tokens == num_active


def test_watermark_status_partitions_finished_requests(dummy_test_vectors):
    """Each finished request gets exactly one watermark status."""
    output_processor = OutputProcessor(dummy_test_vectors.tokenizer, collect_stats=True)
    prompt_token_ids = dummy_test_vectors.prompt_tokens[0]

    def make_request(
        request_id: str,
        sampling_params: SamplingParams | None = None,
        pooling_params: PoolingParams | None = None,
    ) -> EngineCoreRequest:
        return EngineCoreRequest(
            request_id=request_id,
            external_req_id=f"{request_id}-ext",
            prompt_token_ids=prompt_token_ids,
            mm_features=None,
            arrival_time=0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            sampling_params=sampling_params,
            pooling_params=pooling_params,
        )

    # The frontend resolves the flags before the request reaches the
    # OutputProcessor; set them as it does.
    def resolved(watermarking: bool, skipped: bool, n: int = 1) -> SamplingParams:
        params = SamplingParams(n=n, watermarking=watermarking)
        params._watermarking_skipped = skipped
        return params

    finish_reasons = {
        "wm": FinishReason.ABORT,
        "skip": FinishReason.STOP,
        # A re-resolved request can carry both flags; it is watermarked.
        "sticky": FinishReason.STOP,
        "off": FinishReason.ERROR,
        "pool": FinishReason.STOP,
    }
    output_processor.add_request(make_request("wm", resolved(True, False)), None)
    output_processor.add_request(make_request("skip", resolved(False, True)), None)
    output_processor.add_request(make_request("sticky", resolved(True, True)), None)
    output_processor.add_request(make_request("off", resolved(False, False)), None)
    output_processor.add_request(
        make_request("pool", pooling_params=PoolingParams(task="embed")), None
    )
    parent_req = ParentRequest(make_request("parent", resolved(True, False, n=2)))
    for idx in range(2):
        child_id, child_params = parent_req.get_child_info(idx)
        output_processor.add_request(
            make_request(child_id, child_params), None, parent_req, idx
        )
        finish_reasons[child_id] = FinishReason.LENGTH

    outputs = [
        EngineCoreOutput(
            request_id=request_id,
            new_token_ids=[] if request_id == "pool" else [prompt_token_ids[0]],
            pooling_output=torch.tensor([1.0]) if request_id == "pool" else None,
            finish_reason=finish_reason,
        )
        for request_id, finish_reason in finish_reasons.items()
    ]
    iteration_stats = IterationStats()
    output_processor.process_outputs(outputs, time.monotonic(), iteration_stats)

    vllm_config = dummy_test_vectors.vllm_config
    vllm_config.watermark_config = WatermarkConfig(key=42)
    try:
        PrometheusStatLogger(vllm_config).record(
            scheduler_stats=None, iteration_stats=iteration_stats
        )
        totals: dict[str, dict[str, float]] = {}
        for metric in prometheus_client.REGISTRY.collect():
            for sample in metric.samples:
                if sample.name in (
                    "vllm:watermark_requests_total",
                    "vllm:request_success_total",
                ):
                    label = sample.labels.get("status", "all")
                    by_label = totals.setdefault(sample.name, {})
                    by_label[label] = by_label.get(label, 0) + sample.value
    finally:
        unregister_vllm_metrics()

    status = totals["vllm:watermark_requests_total"]
    assert status == {"watermarked": 4, "skipped": 1, "not_watermarked": 2}
    assert sum(status.values()) == totals["vllm:request_success_total"]["all"]


@pytest.mark.parametrize("collect_stats", [True, False])
def test_lora_request_tracking(collect_stats: bool, dummy_test_vectors):
    """Test LoRA request lifecycle tracking through waiting -> running -> finished."""
    output_processor = OutputProcessor(
        dummy_test_vectors.tokenizer, collect_stats=collect_stats
    )
    engine_core_timestamp = time.monotonic()

    # Create LoRA requests
    lora1 = LoRARequest(lora_name="lora-1", lora_int_id=1, lora_path="/path/to/lora1")
    lora2 = LoRARequest(lora_name="lora-2", lora_int_id=2, lora_path="/path/to/lora2")

    # Create requests with different LoRA adapters:
    # - request-0: lora-1
    # - request-1: lora-2
    # - request-2: None (no LoRA)
    lora_assignments = [lora1, lora2, None]
    requests = [
        EngineCoreRequest(
            request_id=f"request-{idx}-int",
            external_req_id=f"request-{idx}",
            prompt_token_ids=prompt_tokens,
            mm_features=None,
            arrival_time=0,
            lora_request=lora_assignments[idx],
            cache_salt=None,
            data_parallel_rank=None,
            sampling_params=SamplingParams(),
            pooling_params=None,
        )
        for idx, prompt_tokens in enumerate(dummy_test_vectors.prompt_tokens)
    ]

    engine_core = MockEngineCore(
        dummy_test_vectors.generation_tokens,
        dummy_test_vectors.prompt_tokens,
        request_ids=[req.request_id for req in requests],
    )

    # Add all requests to the OutputProcessor
    for request in requests:
        output_processor.add_request(request, None)

    # First iteration: process outputs with QUEUED events
    outputs = EngineCoreOutputs(
        outputs=engine_core.get_outputs(), scheduler_stats=SchedulerStats()
    )
    for output in outputs.outputs:
        output.events = [
            EngineCoreEvent.new_event(EngineCoreEventType.QUEUED, engine_core_timestamp)
        ]

    iteration_stats = IterationStats() if collect_stats else None
    output_processor.process_outputs(
        outputs.outputs, engine_core_timestamp, iteration_stats
    )
    assert outputs.scheduler_stats is not None
    output_processor.update_scheduler_stats(outputs.scheduler_stats)

    if collect_stats:
        # Verify waiting counts
        assert outputs.scheduler_stats.waiting_lora_adapters.get("lora-1") == 1
        assert outputs.scheduler_stats.waiting_lora_adapters.get("lora-2") == 1
        assert outputs.scheduler_stats.running_lora_adapters.get("lora-1") == 0
        assert outputs.scheduler_stats.running_lora_adapters.get("lora-2") == 0
        # Verify internal state
        assert len(output_processor.lora_states.requests) == 2
        assert "lora-1" in output_processor.lora_states.requests
        assert "lora-2" in output_processor.lora_states.requests
    else:
        # When collect_stats=False, no tracking should occur
        assert iteration_stats is None
        assert len(output_processor.lora_states.requests) == 0

    # Second iteration: process outputs with SCHEDULED events
    outputs = EngineCoreOutputs(
        outputs=engine_core.get_outputs(), scheduler_stats=SchedulerStats()
    )
    for output in outputs.outputs:
        output.events = [
            EngineCoreEvent.new_event(
                EngineCoreEventType.SCHEDULED, engine_core_timestamp
            )
        ]

    iteration_stats = IterationStats() if collect_stats else None
    output_processor.process_outputs(
        outputs.outputs, engine_core_timestamp, iteration_stats
    )
    assert outputs.scheduler_stats is not None
    output_processor.update_scheduler_stats(outputs.scheduler_stats)

    if collect_stats:
        # Verify running counts
        assert outputs.scheduler_stats.waiting_lora_adapters.get("lora-1") == 0
        assert outputs.scheduler_stats.waiting_lora_adapters.get("lora-2") == 0
        assert outputs.scheduler_stats.running_lora_adapters.get("lora-1") == 1
        assert outputs.scheduler_stats.running_lora_adapters.get("lora-2") == 1
    else:
        assert iteration_stats is None
        assert len(output_processor.lora_states.requests) == 0

    # Third iteration: finish request-0 (lora-1)
    outputs = EngineCoreOutputs(
        outputs=engine_core.get_outputs(), scheduler_stats=SchedulerStats()
    )
    # Find and mark request-0-int as finished (it uses lora-1)
    for output in outputs.outputs:
        if output.request_id == "request-0-int":
            output.finish_reason = FinishReason.LENGTH
            break

    iteration_stats = IterationStats() if collect_stats else None
    output_processor.process_outputs(
        outputs.outputs, engine_core_timestamp, iteration_stats
    )
    assert outputs.scheduler_stats is not None
    output_processor.update_scheduler_stats(outputs.scheduler_stats)

    if collect_stats:
        # lora-1 should be removed since no requests remain
        assert "lora-1" not in output_processor.lora_states.requests
        # lora-2 should still be running
        assert outputs.scheduler_stats.running_lora_adapters.get("lora-2") == 1
        assert len(output_processor.lora_states.requests) == 1
    else:
        assert len(output_processor.lora_states.requests) == 0

    # Fourth iteration: finish request-1 (lora-2)
    outputs = EngineCoreOutputs(
        outputs=engine_core.get_outputs(), scheduler_stats=SchedulerStats()
    )
    # Find and mark request-1-int as finished (it uses lora-2)
    for output in outputs.outputs:
        if output.request_id == "request-1-int":
            output.finish_reason = FinishReason.LENGTH
            break

    iteration_stats = IterationStats() if collect_stats else None
    output_processor.process_outputs(
        outputs.outputs, engine_core_timestamp, iteration_stats
    )
    assert outputs.scheduler_stats is not None
    output_processor.update_scheduler_stats(outputs.scheduler_stats)

    if collect_stats:
        # lora-2 should be removed since no requests remain
        assert "lora-2" not in output_processor.lora_states.requests
        assert len(outputs.scheduler_stats.running_lora_adapters) == 0
        assert len(output_processor.lora_states.requests) == 0
    else:
        assert len(output_processor.lora_states.requests) == 0

    # Finish the last request (no LoRA)
    outputs = EngineCoreOutputs(
        outputs=engine_core.get_outputs(), scheduler_stats=SchedulerStats()
    )
    # Find and mark request-2-int as finished (it has no LoRA)
    for output in outputs.outputs:
        if output.request_id == "request-2-int":
            output.finish_reason = FinishReason.LENGTH
            break

    iteration_stats = IterationStats() if collect_stats else None
    output_processor.process_outputs(
        outputs.outputs, engine_core_timestamp, iteration_stats
    )
    assert outputs.scheduler_stats is not None
    output_processor.update_scheduler_stats(outputs.scheduler_stats)

    # Verify all requests are finished
    assert output_processor.get_num_unfinished_requests() == 0


@pytest.mark.asyncio
async def test_request_output_collector():
    NUM_REQS = 3
    TEXT = "a"
    routed_experts = np.arange(12, dtype=np.uint8).reshape(2, 3, 2)

    def make_outputs() -> list[RequestOutput]:
        return [
            RequestOutput(
                request_id="my-request-id",
                prompt=None,
                prompt_token_ids=[1, 2, 3],
                prompt_logprobs=None,
                outputs=[
                    CompletionOutput(
                        index=0,
                        text=TEXT,
                        token_ids=[idx],
                        cumulative_logprob=(idx + 1 * 1.0),
                        logprobs=[{"a": idx, "b": idx}],  # type: ignore[dict-item]
                        routed_experts=(
                            routed_experts if idx == NUM_REQS - 1 else None
                        ),
                        finish_reason="length" if (idx == NUM_REQS - 1) else None,
                    )
                ],
                finished=(idx == NUM_REQS - 1),
                metrics=RequestStateStats(last_token_ts=2.0 + idx),
            )
            for idx in range(NUM_REQS)
        ]

    collector = RequestOutputCollector(
        RequestOutputKind.DELTA, request_id="my-request-id-int"
    )

    # CASE 1: Put then get.
    outputs = make_outputs()
    collector.put(outputs[0])
    output = await collector.get()
    assert isinstance(output.outputs, list)
    assert not collector.ready.is_set()
    assert collector.output is None
    assert output.outputs[0].text == "a"
    assert output.outputs[0].token_ids == [0]
    assert output.metrics is not None
    assert output.metrics.last_token_ts == 2.0

    # CASE 2: 2 puts then get.
    num_to_put = 2
    outputs = make_outputs()
    for i in range(num_to_put):
        collector.put(outputs[i])
    output = await collector.get()
    assert isinstance(output.outputs, list)
    assert not collector.ready.is_set()
    assert collector.output is None

    assert not output.finished
    assert output.metrics is not None
    assert output.metrics.last_token_ts == 3.0
    # Text, token_ids, and logprobs should get merged.
    assert output.outputs[0].text == TEXT * num_to_put
    for tok_0, tok_1 in zip(output.outputs[0].token_ids, list(range(num_to_put))):
        assert tok_0 == tok_1
    assert len(output.outputs[0].logprobs) == num_to_put

    # Cumulative logprobs should be the last one.
    cumulative_logprob_expected = 1.0 * num_to_put
    assert output.outputs[0].cumulative_logprob == cumulative_logprob_expected

    # CASE 3: Put all 3 (including a finished).
    num_to_put = 3
    outputs = make_outputs()
    for i in range(num_to_put):
        collector.put(outputs[i])
    output = await collector.get()
    assert isinstance(output.outputs, list)
    assert not collector.ready.is_set()
    assert collector.output is None

    assert output.finished
    assert output.metrics is not None
    assert output.metrics.last_token_ts == 4.0
    assert output.outputs[0].finish_reason == "length"
    np.testing.assert_array_equal(output.outputs[0].routed_experts, routed_experts)
    # Text, token_ids, and logprobs should get merged.
    assert output.outputs[0].text == TEXT * num_to_put
    for tok_0, tok_1 in zip(output.outputs[0].token_ids, list(range(num_to_put))):
        assert tok_0 == tok_1
    assert len(output.outputs[0].logprobs) == num_to_put

    # Cumulative logprobs should be the last one.
    cumulative_logprob_expected = 1.0 * num_to_put
    assert output.outputs[0].cumulative_logprob == cumulative_logprob_expected


def test_routed_experts_are_accumulated_until_finish():
    state = RequestState(
        request_id="request-int",
        external_req_id="request",
        parent_req=None,
        request_index=0,
        lora_request=None,
        output_kind=RequestOutputKind.DELTA,
        prompt="prompt",
        prompt_token_ids=[1, 2, 3, 4],
        prompt_embeds=None,
        logprobs_processor=Mock(
            logprobs=None,
            cumulative_logprob=0.0,
            pop_prompt_logprobs=Mock(return_value=None),
        ),
        detokenizer=Mock(get_next_output_text=Mock(return_value="")),
        max_tokens_param=2,
        arrival_time=0.0,
        queue=None,
        collect_stats=False,
        stream_interval=1,
    )
    prompt_chunk = np.arange(24, dtype=np.uint8).reshape(4, 3, 2)
    decode_chunk = np.arange(12, dtype=np.uint8).reshape(2, 3, 2) + 24
    state.routed_experts_chunks.append(prompt_chunk)

    partial = state.make_request_output([5], None, None, None)
    assert partial is not None
    assert isinstance(partial.outputs, list)
    assert partial.outputs[0].routed_experts is None

    state.routed_experts_chunks.append(decode_chunk)
    finished = state.make_request_output([6], None, FinishReason.LENGTH, None)
    assert finished is not None
    assert isinstance(finished.outputs, list)
    np.testing.assert_array_equal(
        finished.outputs[0].routed_experts,
        np.concatenate((prompt_chunk, decode_chunk)),
    )


@pytest.mark.asyncio
async def test_cumulative_output_collector_n():
    """Test collector correctly handles multiple outputs by index."""
    collector = RequestOutputCollector(
        RequestOutputKind.CUMULATIVE, request_id="my-request-id-int"
    )
    outputs = [
        RequestOutput(
            request_id="my-request-id",
            prompt=None,
            prompt_token_ids=[1, 2, 3],
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text="a",
                    token_ids=[0],
                    cumulative_logprob=None,
                    logprobs=None,
                    finish_reason=None,
                ),
                CompletionOutput(
                    index=1,
                    text="b",
                    token_ids=[1],
                    cumulative_logprob=None,
                    logprobs=None,
                    finish_reason=None,
                ),
            ],
            finished=False,
        ),
        RequestOutput(
            request_id="my-request-id",
            prompt=None,
            prompt_token_ids=[1, 2, 3],
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text="ab",
                    token_ids=[0, 1],
                    cumulative_logprob=None,
                    logprobs=None,
                    finish_reason=None,
                ),
                CompletionOutput(
                    index=2,
                    text="c",
                    token_ids=[2],
                    cumulative_logprob=None,
                    logprobs=None,
                    finish_reason=None,
                ),
            ],
            finished=False,
        ),
    ]
    for output in outputs:
        collector.put(output)

    # Get the output and check that the text and token_ids are correct.
    result = await collector.get()
    assert isinstance(result.outputs, list)
    # We are expecting
    # [{index: 0, text: "ab"}, {index: 1, text: "b"}, {index: 2, text: "c"}]
    assert len(result.outputs) == 3
    # First is the one where index is 0
    first = [k for k in result.outputs if k.index == 0]
    assert len(first) == 1
    assert first[0].text == "ab"

    # Second is the one where index is 1
    second = [k for k in result.outputs if k.index == 1]
    assert len(second) == 1
    assert second[0].text == "b"
    assert second[0].token_ids == [1]

    # Third is the one where index is 2
    third = [k for k in result.outputs if k.index == 2]
    assert len(third) == 1
    assert third[0].text == "c"


def _make_boundary_output(
    token_id: int, finish_reason: str | None, finished: bool = False
) -> RequestOutput:
    return RequestOutput(
        request_id="my-request-id",
        prompt=None,
        prompt_token_ids=[1, 2, 3],
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(
                index=0,
                text="a",
                token_ids=[token_id],
                cumulative_logprob=None,
                logprobs=None,
                finish_reason=finish_reason,
            )
        ],
        finished=finished,
    )


@pytest.mark.asyncio
async def test_streaming_input_collector_preserves_chunk_boundary():
    """A pending chunk-boundary marker (finish_reason on a non-finished
    output) must not be erased by merging the next chunk's output into it."""
    collector = StreamingInputOutputCollector(
        RequestOutputKind.DELTA, request_id="my-request-id-int"
    )

    collector.put(_make_boundary_output(0, "stop"))
    collector.put(_make_boundary_output(1, None))
    collector.put(_make_boundary_output(2, None))

    boundary = await collector.get()
    assert isinstance(boundary.outputs, list)
    assert boundary.outputs[0].finish_reason == "stop"
    assert boundary.outputs[0].token_ids == [0]

    following = await collector.get()
    assert isinstance(following.outputs, list)
    assert following.outputs[0].finish_reason is None
    assert following.outputs[0].token_ids == [1, 2]

    assert collector.output is None
    assert not collector._backlog
    assert not collector.ready.is_set()


def _make_streaming_input_request(
    request_id: str, prompt_token_ids: list[int], detokenize: bool = False
) -> EngineCoreRequest:
    """One chunk of a streaming-input (resumable) request."""
    return EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        mm_features=None,
        sampling_params=SamplingParams(
            detokenize=detokenize, output_kind=RequestOutputKind.DELTA
        ),
        pooling_params=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        resumable=True,
        external_req_id=f"{request_id}-ext",
    )


def _add_streaming_request_with_queued_chunk(
    processor: OutputProcessor, request_id: str
) -> RequestOutputCollector:
    queue = RequestOutputCollector(RequestOutputKind.DELTA, request_id=request_id)
    processor.add_request(
        _make_streaming_input_request(request_id, [1, 2, 3]), None, queue=queue
    )
    processor.add_request(_make_streaming_input_request(request_id, [7, 8]), None)
    return queue


def test_streaming_input_stop_is_chunk_boundary():
    """STOP is a per-chunk boundary: finished is forced False, the queued
    chunk is applied, and the request state stays alive."""
    processor = OutputProcessor(None, collect_stats=False)
    queue = _add_streaming_request_with_queued_chunk(processor, "stream-req")

    processed = processor.process_outputs(
        [
            EngineCoreOutput(
                request_id="stream-req",
                new_token_ids=[4],
                finish_reason=FinishReason.STOP,
            )
        ]
    )

    assert processed.reqs_to_abort == []
    assert processor.get_num_unfinished_requests() == 1
    output = queue.get_nowait()
    assert output is not None
    assert isinstance(output.outputs, list)
    assert output.finished is False
    assert output.outputs[0].finish_reason == "stop"
    req_state = processor.request_states["stream-req"]
    assert req_state.prompt_token_ids is not None
    assert req_state.prompt_token_ids[-2:] == [7, 8]


def test_streaming_input_dropped_chunk_restores_prompt():
    """A dropped chunk must not count toward the next turn's prefill."""
    processor = OutputProcessor(None, collect_stats=False)
    request_id = "stream-req"
    queue = _add_streaming_request_with_queued_chunk(processor, request_id)
    processor.add_request(_make_streaming_input_request(request_id, [11]), None)

    def finish_turn(token_ids: list[int]) -> RequestOutput:
        processor.process_outputs(
            [EngineCoreOutput(request_id, token_ids, finish_reason=FinishReason.LENGTH)]
        )
        output = queue.get_nowait()
        assert isinstance(output, RequestOutput)
        return output

    first = finish_turn([4, 5])
    assert processor.get_num_queued_tokens() == 6

    dropped = finish_turn([])
    assert dropped.prompt_token_ids == first.prompt_token_ids
    assert processor.get_num_queued_tokens() == 5

    assert finish_turn([12]).prompt_token_ids == [1, 2, 3, 4, 11]


def test_streaming_input_prompt_keeps_prior_output_tokens():
    """Each turn's prompt includes all but the last output token of the prior
    turns, without changing the prompt of already emitted outputs."""
    processor = OutputProcessor(None, collect_stats=False)
    queue = _add_streaming_request_with_queued_chunk(processor, "stream-req")
    processor.add_request(_make_streaming_input_request("stream-req", [11]), None)

    outputs = []
    for new_token_ids in ([4, 5], [9, 10], [12]):
        processor.process_outputs(
            [
                EngineCoreOutput(
                    request_id="stream-req",
                    new_token_ids=new_token_ids,
                    finish_reason=FinishReason.STOP,
                )
            ]
        )
        outputs.append(queue.get_nowait())

    assert [output.prompt_token_ids for output in outputs] == [
        [1, 2, 3],
        [1, 2, 3, 4, 7, 8],
        [1, 2, 3, 4, 7, 8, 9, 11],
    ]


@pytest.mark.parametrize("finish_reason", [FinishReason.ABORT, FinishReason.ERROR])
def test_streaming_input_abort_error_is_terminal(finish_reason: FinishReason):
    """ABORT/ERROR is terminal, not a chunk boundary: finished stays True,
    the state is freed, and an abort is routed back to the engine core."""
    processor = OutputProcessor(None, collect_stats=False)
    queue = _add_streaming_request_with_queued_chunk(processor, "stream-req")

    processed = processor.process_outputs(
        [
            EngineCoreOutput(
                request_id="stream-req",
                new_token_ids=[],
                finish_reason=finish_reason,
            )
        ]
    )

    assert processor.get_num_unfinished_requests() == 0
    assert processed.reqs_to_abort == ["stream-req"]
    output = queue.get_nowait()
    assert output is not None
    assert isinstance(output.outputs, list)
    assert output.finished is True
    assert output.outputs[0].finish_reason == str(finish_reason)


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("dropped_chunk", [False, True])
@pytest.mark.parametrize("next_prompt", ["text", "special", "resend"])
def test_streaming_input_chunk_text_follows_its_prompt(
    next_prompt: str,
    dropped_chunk: bool,
    fast: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """After a chunk that ends partway through a character, the next chunk's
    text must not start with U+FFFD, unless its prompt re-sends the dropped token
    (as Voxtral realtime does), which completes the character. A chunk dropped by
    the scheduler in between has no effect."""
    if not fast:
        monkeypatch.setattr(
            "vllm.v1.engine.detokenizer.uses_fast_detokenizer", lambda _: False
        )
    tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    emoji_ids = encode("😀")
    assert len(emoji_ids) == 2  # one character, two byte-level tokens

    processor = OutputProcessor(tokenizer, collect_stats=False)
    queue = RequestOutputCollector(RequestOutputKind.DELTA, request_id="stream-req")

    def run_chunk(prompt_ids: list[int], new_token_ids: list[int]) -> str:
        processor.add_request(
            _make_streaming_input_request("stream-req", prompt_ids, detokenize=True),
            None,
            queue=queue,
        )
        processor.process_outputs(
            [
                EngineCoreOutput(
                    request_id="stream-req",
                    new_token_ids=new_token_ids,
                    finish_reason=FinishReason.LENGTH,
                )
            ]
        )
        output = queue.get_nowait()
        assert isinstance(output, RequestOutput)
        return output.outputs[0].text

    assert run_chunk(encode("Hi"), encode(" a") + emoji_ids[:1]) == " a"
    if dropped_chunk:
        assert run_chunk(encode(" dropped"), []) == ""

    if next_prompt == "resend":
        assert run_chunk(emoji_ids[:1], emoji_ids[1:]) == "😀"
    else:
        prompt_ids = (
            encode(" there") if next_prompt == "text" else [tokenizer.eos_token_id] * 4
        )
        assert run_chunk(prompt_ids, encode(" ok")) == " ok"


@pytest.mark.asyncio
async def test_streaming_input_per_chunk_output_kind_collector_merges_correctly():
    """StreamingInputOutputCollector must aggregate per-chunk outputs using
    each chunk's output_kind rather than freezing the session default."""
    # Session default DELTA, chunk emits CUMULATIVE outputs while consumer lags.
    delta_session = StreamingInputOutputCollector(
        RequestOutputKind.DELTA, request_id="req-delta-default"
    )
    delta_session.put(
        RequestOutput(
            request_id="req-delta-default",
            prompt=None,
            prompt_token_ids=[1],
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text="H",
                    token_ids=[10],
                    cumulative_logprob=None,
                    logprobs=None,
                )
            ],
            finished=False,
        ),
        aggregate=False,
    )
    delta_session.put(
        RequestOutput(
            request_id="req-delta-default",
            prompt=None,
            prompt_token_ids=[1],
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text="He",
                    token_ids=[10, 11],
                    cumulative_logprob=None,
                    logprobs=None,
                    finish_reason="stop",
                )
            ],
            finished=False,
        ),
        aggregate=False,
    )
    # Next chunk in DELTA mode arriving before the first chunk is consumed.
    delta_session.put(
        RequestOutput(
            request_id="req-delta-default",
            prompt=None,
            prompt_token_ids=[1, 10, 2],
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text="l",
                    token_ids=[12],
                    cumulative_logprob=None,
                    logprobs=None,
                )
            ],
            finished=False,
        ),
        aggregate=True,
    )
    delta_session.put(
        RequestOutput(
            request_id="req-delta-default",
            prompt=None,
            prompt_token_ids=[1, 10, 2],
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text="lo",
                    token_ids=[13],
                    cumulative_logprob=None,
                    logprobs=None,
                    finish_reason="stop",
                )
            ],
            finished=False,
        ),
        aggregate=True,
    )

    first_chunk = await delta_session.get()
    assert isinstance(first_chunk.outputs, list)
    assert first_chunk.outputs[0].text == "He"
    assert first_chunk.outputs[0].token_ids == [10, 11]
    assert first_chunk.outputs[0].finish_reason == "stop"

    second_chunk = await delta_session.get()
    assert isinstance(second_chunk.outputs, list)
    assert second_chunk.outputs[0].text == "llo"
    assert second_chunk.outputs[0].token_ids == [12, 13]
    assert second_chunk.outputs[0].finish_reason == "stop"

    # Session default CUMULATIVE, chunk emits DELTA outputs while consumer lags.
    cumul_session = StreamingInputOutputCollector(
        RequestOutputKind.CUMULATIVE, request_id="req-cumul-default"
    )
    cumul_session.put(
        RequestOutput(
            request_id="req-cumul-default",
            prompt=None,
            prompt_token_ids=[1],
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text="H",
                    token_ids=[10],
                    cumulative_logprob=None,
                    logprobs=None,
                )
            ],
            finished=False,
        ),
        aggregate=True,
    )
    cumul_session.put(
        RequestOutput(
            request_id="req-cumul-default",
            prompt=None,
            prompt_token_ids=[1],
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text="e",
                    token_ids=[11],
                    cumulative_logprob=None,
                    logprobs=None,
                    finish_reason="stop",
                )
            ],
            finished=False,
        ),
        aggregate=True,
    )

    merged_delta = await cumul_session.get()
    assert isinstance(merged_delta.outputs, list)
    assert merged_delta.outputs[0].text == "He"
    assert merged_delta.outputs[0].token_ids == [10, 11]
    assert merged_delta.outputs[0].finish_reason == "stop"


@pytest.mark.asyncio
@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize(
    ("initial_kind", "chunk_kinds", "bunched", "expected_templates"),
    [
        (
            RequestOutputKind.DELTA,
            [
                RequestOutputKind.DELTA,
                RequestOutputKind.CUMULATIVE,
                RequestOutputKind.DELTA,
                RequestOutputKind.CUMULATIVE,
            ],
            False,
            [
                ("H", [0]),
                ("e", [1]),
                ("l", [2]),
                ("lo", [2, 3]),
                ("!", [4]),
                ("?", [5]),
                ("A", [6]),
                ("AB", [6, 7]),
            ],
        ),
        (
            RequestOutputKind.CUMULATIVE,
            [
                RequestOutputKind.CUMULATIVE,
                RequestOutputKind.DELTA,
                RequestOutputKind.CUMULATIVE,
                RequestOutputKind.DELTA,
            ],
            False,
            [
                ("H", [0]),
                ("He", [0, 1]),
                ("l", [2]),
                ("o", [3]),
                ("!", [4]),
                ("!?", [4, 5]),
                ("A", [6]),
                ("B", [7]),
            ],
        ),
        # Bunched chunks (all queued before any output arrives) with mixed kinds
        (
            RequestOutputKind.DELTA,
            [RequestOutputKind.CUMULATIVE, RequestOutputKind.DELTA],
            True,
            [
                ("H", [0]),
                ("He", [0, 1]),
                ("l", [2]),
                ("o", [3]),
            ],
        ),
        (
            RequestOutputKind.CUMULATIVE,
            [RequestOutputKind.DELTA, RequestOutputKind.CUMULATIVE],
            True,
            [
                ("H", [0]),
                ("e", [1]),
                ("l", [2]),
                ("lo", [2, 3]),
            ],
        ),
    ],
)
async def test_streaming_input_per_chunk_output_kind_end_to_end(
    initial_kind: RequestOutputKind,
    chunk_kinds: list[RequestOutputKind],
    bunched: bool,
    expected_templates: list[tuple[str, list[int]]],
    fast: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """Per-chunk output_kind overrides (including mid-session DELTA <-> CUMULATIVE
    switches) must emit turn-scoped delta/cumulative text and tokens cleanly."""
    if not fast:
        monkeypatch.setattr(
            "vllm.v1.engine.detokenizer.uses_fast_detokenizer", lambda _: False
        )
    tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    # Four two-token turns: ("H", "e"), ("l", "o"), ("!", "?"), ("A", "B")
    turn_tokens = [
        (encode("H")[0], encode("e")[0]),
        (encode("l")[0], encode("o")[0]),
        (encode("!")[0], encode("?")[0]),
        (encode("A")[0], encode("B")[0]),
    ]
    flat_tokens = [tok for pair in turn_tokens for tok in pair]
    expected_steps = [
        (text, [flat_tokens[idx] for idx in idxs]) for text, idxs in expected_templates
    ]

    def make_req(
        prompt_ids: list[int], output_kind: RequestOutputKind
    ) -> EngineCoreRequest:
        return EngineCoreRequest(
            request_id="stream-kind-req",
            prompt_token_ids=prompt_ids,
            mm_features=None,
            sampling_params=SamplingParams(detokenize=True, output_kind=output_kind),
            pooling_params=None,
            arrival_time=0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            resumable=True,
            external_req_id="stream-kind-ext",
        )

    processor = OutputProcessor(tokenizer, collect_stats=False)
    queue = StreamingInputOutputCollector(initial_kind, request_id="stream-kind-req")
    processor.add_request(
        make_req(encode("Turn 0:"), chunk_kinds[0]), None, queue=queue
    )
    if bunched:
        for turn_idx in range(1, len(chunk_kinds)):
            processor.add_request(
                make_req(encode(f" Turn {turn_idx}:"), chunk_kinds[turn_idx]), None
            )

    observed: list[tuple[str, list[int]]] = []
    for turn_idx, kind in enumerate(chunk_kinds):
        if not bunched and turn_idx > 0:
            processor.add_request(make_req(encode(f" Turn {turn_idx}:"), kind), None)

        tok_a, tok_b = turn_tokens[turn_idx]
        for step_tokens, finish_reason in (
            ([tok_a], None),
            ([tok_b], FinishReason.LENGTH),
        ):
            processor.process_outputs(
                [
                    EngineCoreOutput(
                        request_id="stream-kind-req",
                        new_token_ids=step_tokens,
                        finish_reason=finish_reason,
                    )
                ]
            )
            out = queue.get_nowait()
            assert isinstance(out, RequestOutput)
            assert out.finished is False
            observed.append((out.outputs[0].text, list(out.outputs[0].token_ids)))

    assert observed == expected_steps


@pytest.mark.asyncio
async def test_streaming_input_per_chunk_output_kind_dropped_chunk_and_logprobs():
    """A dropped chunk restores output_kind, and turn-scoped CUMULATIVE outputs
    slice sample logprobs to match turn-scoped token_ids."""
    processor = OutputProcessor(None, collect_stats=False)
    queue = StreamingInputOutputCollector(
        RequestOutputKind.DELTA, request_id="stream-lp-req"
    )

    def make_req(
        prompt_ids: list[int], output_kind: RequestOutputKind
    ) -> EngineCoreRequest:
        return EngineCoreRequest(
            request_id="stream-lp-req",
            prompt_token_ids=prompt_ids,
            mm_features=None,
            sampling_params=SamplingParams(
                detokenize=False, logprobs=1, output_kind=output_kind
            ),
            pooling_params=None,
            arrival_time=0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            resumable=True,
            external_req_id="stream-lp-ext",
        )

    def step_outputs(tok_ids: list[int], lp_vals: list[float], finish_reason=None):
        if tok_ids:
            packed = LogprobsLists(
                logprob_token_ids=np.array([[t] for t in tok_ids], dtype=np.int32),
                logprobs=np.array([[v] for v in lp_vals], dtype=np.float32),
                sampled_token_ranks=np.ones(len(tok_ids), dtype=np.int64),
                cu_num_generated_tokens=[0, len(tok_ids)],
            )
        else:
            packed = None
        processor.process_outputs(
            [
                EngineCoreOutput(
                    request_id="stream-lp-req",
                    new_token_ids=tok_ids,
                    finish_reason=finish_reason,
                )
            ],
            packed_logprobs=packed,
        )

    # Turn 1: DELTA (2 tokens)
    processor.add_request(make_req([1, 2], RequestOutputKind.DELTA), None, queue=queue)
    # Turn 2: CUMULATIVE (will be dropped by scheduler)
    processor.add_request(make_req([3], RequestOutputKind.CUMULATIVE), None)

    # Turn 1 completes with tokens [10, 11]
    step_outputs([10], [-0.1])
    out1_a = queue.get_nowait()
    assert isinstance(out1_a, RequestOutput)
    assert out1_a.outputs[0].token_ids == [10]
    assert out1_a.outputs[0].logprobs is not None
    assert out1_a.outputs[0].logprobs[0][10].logprob == pytest.approx(-0.1)

    step_outputs([11], [-0.2], FinishReason.LENGTH)
    out1_b = queue.get_nowait()
    assert isinstance(out1_b, RequestOutput)
    assert out1_b.outputs[0].token_ids == [11]

    # Turn 2 dropped: empty LENGTH output must restore DELTA output_kind
    step_outputs([], [], FinishReason.LENGTH)
    out2_dropped = queue.get_nowait()
    assert isinstance(out2_dropped, RequestOutput)
    assert out2_dropped.outputs[0].token_ids == []
    assert (
        processor.request_states["stream-lp-req"].output_kind == RequestOutputKind.DELTA
    )

    # Queue Turn 3 (CUMULATIVE) and Turn 4 (DELTA) after Turn 2 is dropped
    processor.add_request(make_req([4], RequestOutputKind.CUMULATIVE), None)
    processor.add_request(make_req([5], RequestOutputKind.DELTA), None)

    # Turn 3 (CUMULATIVE): must emit only Turn 3's tokens and matching logprobs
    step_outputs([20], [-0.3])
    out3_a = queue.get_nowait()
    assert isinstance(out3_a, RequestOutput)
    assert out3_a.outputs[0].token_ids == [20]
    assert out3_a.outputs[0].logprobs is not None
    assert len(out3_a.outputs[0].logprobs) == 1
    assert out3_a.outputs[0].logprobs[0][20].logprob == pytest.approx(-0.3)

    step_outputs([21], [-0.4], FinishReason.LENGTH)
    out3_b = queue.get_nowait()
    assert isinstance(out3_b, RequestOutput)
    assert out3_b.outputs[0].token_ids == [20, 21]
    assert out3_b.outputs[0].logprobs is not None
    assert len(out3_b.outputs[0].logprobs) == 2
    assert out3_b.outputs[0].logprobs[0][20].logprob == pytest.approx(-0.3)
    assert out3_b.outputs[0].logprobs[1][21].logprob == pytest.approx(-0.4)

    # Turn 4 (DELTA): must emit only Turn 4's token [30] and its logprob
    step_outputs([30], [-0.5], FinishReason.STOP)
    out4 = queue.get_nowait()
    assert isinstance(out4, RequestOutput)
    assert out4.outputs[0].token_ids == [30]
    assert out4.outputs[0].logprobs is not None
    assert len(out4.outputs[0].logprobs) == 1
    assert out4.outputs[0].logprobs[0][30].logprob == pytest.approx(-0.5)


def test_streaming_input_per_chunk_output_kind_stream_interval():
    """Switching from CUMULATIVE to DELTA mid-session with stream_interval > 1
    must emit Turn 2's first token immediately rather than waiting for the
    cumulative session token count to reach stream_interval."""
    processor = OutputProcessor(None, collect_stats=False, stream_interval=3)
    queue = StreamingInputOutputCollector(
        RequestOutputKind.CUMULATIVE, request_id="stream-si-req"
    )

    def make_req(
        prompt_ids: list[int], output_kind: RequestOutputKind
    ) -> EngineCoreRequest:
        return EngineCoreRequest(
            request_id="stream-si-req",
            prompt_token_ids=prompt_ids,
            mm_features=None,
            sampling_params=SamplingParams(detokenize=False, output_kind=output_kind),
            pooling_params=None,
            arrival_time=0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            resumable=True,
            external_req_id="stream-si-ext",
        )

    processor.add_request(
        make_req([1], RequestOutputKind.CUMULATIVE), None, queue=queue
    )
    processor.add_request(make_req([2], RequestOutputKind.DELTA), None)

    # Turn 1 (CUMULATIVE) finishes in 2 tokens (< stream_interval=3)
    processor.process_outputs(
        [EngineCoreOutput("stream-si-req", [10], finish_reason=None)]
    )
    out1_a = queue.get_nowait()
    assert isinstance(out1_a, RequestOutput)
    assert out1_a.outputs[0].token_ids == [10]

    processor.process_outputs(
        [EngineCoreOutput("stream-si-req", [11], finish_reason=FinishReason.LENGTH)]
    )
    out1_b = queue.get_nowait()
    assert isinstance(out1_b, RequestOutput)
    assert out1_b.outputs[0].token_ids == [10, 11]

    # Turn 2 (DELTA) first token must be emitted immediately on step 1
    processor.process_outputs(
        [EngineCoreOutput("stream-si-req", [20], finish_reason=None)]
    )
    out2_a = queue.get_nowait()
    assert isinstance(out2_a, RequestOutput)
    assert out2_a.outputs[0].token_ids == [20]


@pytest.mark.parametrize("runner", ["generate", "pooling"])
@pytest.mark.parametrize("abort_by", ["internal", "external"])
def test_abort_requests(runner: str, abort_by: str, dummy_test_vectors):
    output_processor = OutputProcessor(dummy_test_vectors.tokenizer, collect_stats=True)
    requests = [
        EngineCoreRequest(
            request_id=f"request-{idx}",
            external_req_id=f"external-{idx}",
            prompt_token_ids=prompt_tokens,
            mm_features=None,
            arrival_time=0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            sampling_params=SamplingParams() if runner == "generate" else None,
            pooling_params=PoolingParams(task="embed") if runner == "pooling" else None,
        )
        for idx, prompt_tokens in enumerate(dummy_test_vectors.prompt_tokens)
    ]

    for request in requests:
        if runner == "generate":
            assert request.sampling_params is not None
            output_kind = request.sampling_params.output_kind
        else:
            assert request.pooling_params is not None
            output_kind = request.pooling_params.output_kind
        queue = RequestOutputCollector(
            output_kind=output_kind, request_id=request.request_id
        )
        output_processor.add_request(request, None, queue=queue)

    for request in requests:
        if abort_by == "internal":
            output_processor.abort_requests([request.request_id], internal=True)
        else:
            assert request.external_req_id is not None
            output_processor.abort_requests([request.external_req_id], internal=False)


@pytest.mark.parametrize("runner", ["generate", "pooling"])
@pytest.mark.parametrize(
    "error,exception_type",
    [
        (
            RequestError(code="engine_paused", message="paused", retryable=True),
            RetryableRequestError,
        ),
        (
            RequestError(code="validation_error", message="incompatible backend"),
            VLLMValidationError,
        ),
    ],
)
@pytest.mark.skip_global_cleanup
def test_request_rejected_by_engine(runner: str, error, exception_type):
    """A request the engine rejects on arrival (e.g. while paused) raises its
    corresponding exception to the caller, leaves no stats behind, and ends a
    streaming-input session, including any input chunks sent since."""
    output_processor = OutputProcessor(tokenizer=None, collect_stats=True)
    request = EngineCoreRequest(
        request_id="request-0",
        external_req_id="external-0",
        prompt_token_ids=[1, 2],
        mm_features=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        sampling_params=SamplingParams() if runner == "generate" else None,
        pooling_params=PoolingParams(task="embed") if runner == "pooling" else None,
        resumable=runner == "generate",
    )
    queue = RequestOutputCollector(RequestOutputKind.FINAL_ONLY, request.request_id)
    output_processor.add_request(request, None, queue=queue)
    iteration_stats = IterationStats()

    result = output_processor.process_outputs(
        [
            EngineCoreOutput(
                request.request_id, [], finish_reason=FinishReason.ERROR, error=error
            )
        ],
        iteration_stats=iteration_stats,
    )

    assert not output_processor.has_request(request.request_id)
    assert result.reqs_to_abort == ([request.request_id] if request.resumable else [])
    assert not iteration_stats.finished_requests
    assert not iteration_stats.time_to_first_tokens_iter
    with pytest.raises(exception_type, match=error.message):
        queue.get_nowait()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_interval", [1, 10])
async def test_engine_error_follows_unread_output(stream_interval: int):
    """A stream the engine fails, e.g. at the shutdown deadline, first delivers
    the tokens not yet read or held back by the stream interval, and is counted
    in the stats."""
    processor = OutputProcessor(
        None, collect_stats=True, stream_interval=stream_interval
    )
    iteration_stats = IterationStats()
    queue = StreamingInputOutputCollector(RequestOutputKind.DELTA, "stream-req")
    request = _make_streaming_input_request("stream-req", [1, 2, 3])
    processor.add_request(request, None, queue=queue)
    error = RequestError(code="engine_shutting_down", message="down", retryable=True)

    for output in (
        EngineCoreOutput("stream-req", [4]),
        EngineCoreOutput("stream-req", [5]),
        EngineCoreOutput("stream-req", [6]),
        EngineCoreOutput(
            "stream-req", [], finish_reason=FinishReason.ERROR, error=error
        ),
    ):
        processor.process_outputs(
            [output], engine_core_timestamp=1.0, iteration_stats=iteration_stats
        )

    [finished] = iteration_stats.finished_requests
    assert finished.finish_reason == FinishReason.ERROR
    assert finished.num_generation_tokens == 3
    output = await queue.get()
    assert isinstance(output, RequestOutput)
    assert not output.finished
    assert output.outputs[0].token_ids == [4, 5, 6]
    with pytest.raises(RetryableRequestError, match="down"):
        await queue.get()
    assert not queue.ready.is_set()


@pytest.mark.asyncio
async def test_collector_blocks_after_raising_error():
    """A get() after the error was raised waits for the next put(), rather than
    spinning on a stale ready event."""
    queue = RequestOutputCollector(RequestOutputKind.DELTA, "request-0")
    queue.put(RuntimeError("failed"))
    with pytest.raises(RuntimeError, match="failed"):
        await queue.get()
    assert not queue.ready.is_set()


def _add_parallel_request(
    processor: OutputProcessor, output_kind: RequestOutputKind
) -> tuple[RequestOutputCollector, list[str]]:
    """Add an n=2 request, returning its queue and child request IDs."""
    queue = RequestOutputCollector(output_kind, "parent")
    request = _make_streaming_input_request("parent", [1, 2, 3])
    request.resumable = False
    request.sampling_params = SamplingParams(
        n=2, output_kind=output_kind, detokenize=False
    )
    parent = ParentRequest(request)
    child_ids = []
    for index in range(2):
        child_id, params = parent.get_child_info(index)
        child = _make_streaming_input_request(child_id, [1, 2, 3])
        child.resumable = False
        child.external_req_id = request.external_req_id
        child.sampling_params = params
        processor.add_request(child, None, parent, index, queue)
        child_ids.append(child_id)
    return queue, child_ids


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output_kind", [RequestOutputKind.DELTA, RequestOutputKind.FINAL_ONLY]
)
async def test_sibling_finish_does_not_hide_error(output_kind: RequestOutputKind):
    """With n>1, a child's error is raised even if its sibling finishes before
    the caller reads, which marks the parent request as finished."""
    processor = OutputProcessor(None, collect_stats=False)
    queue, child_ids = _add_parallel_request(processor, output_kind)
    error = RequestError(code="engine_paused", message="paused", retryable=True)

    for output in (
        EngineCoreOutput(
            child_ids[1], [], finish_reason=FinishReason.ERROR, error=error
        ),
        EngineCoreOutput(child_ids[0], [4], finish_reason=FinishReason.LENGTH),
    ):
        processor.process_outputs([output])

    with pytest.raises(RetryableRequestError, match="paused"):
        await queue.get()


@pytest.mark.asyncio
async def test_engine_error_follows_unread_output_of_all_siblings():
    """With n>1, tokens held back for every child are delivered when the engine
    fails them all, e.g. at the shutdown deadline."""
    processor = OutputProcessor(None, collect_stats=False, stream_interval=10)
    queue, child_ids = _add_parallel_request(processor, RequestOutputKind.DELTA)
    error = RequestError(code="engine_shutting_down", message="down", retryable=True)

    for tokens in ([4], [5, 6]):
        processor.process_outputs(
            [EngineCoreOutput(child_id, tokens) for child_id in child_ids]
        )
    for child_id in child_ids:
        processor.process_outputs(
            [
                EngineCoreOutput(
                    child_id, [], finish_reason=FinishReason.ERROR, error=error
                )
            ]
        )

    output = await queue.get()
    assert isinstance(output, RequestOutput)
    assert not output.finished
    assert {c.index: list(c.token_ids) for c in output.outputs} == {
        0: [4, 5, 6],
        1: [4, 5, 6],
    }
    with pytest.raises(RetryableRequestError, match="down"):
        await queue.get()


@pytest.mark.parametrize("output_kind", list(RequestOutputKind))
def test_sampling_masks_follow_output_kind(output_kind):
    state = RequestState.__new__(RequestState)
    state.detokenizer = MagicMock()
    state.detokenizer.get_next_output_text.return_value = ""
    state.logprobs_processor = MagicMock()
    state.logprobs_processor.logprobs = None
    state.logprobs_processor.cumulative_logprob = None
    state.output_kind = output_kind
    state.request_index = 0
    state.sampling_mask_chunks = []
    state.routed_experts_chunks = []
    state.aux_objects = None
    state.spec_decode_metrics = None
    state.weight_version_starts = []

    supports = [[10, 11], [20], [30, 31]]
    masks = []
    for position, support in enumerate(supports):
        state.sampling_mask_chunks.append(SamplingMaskLists(np.asarray(support)))
        finish = FinishReason.LENGTH if position == len(supports) - 1 else None
        mask = state._new_completion_output([support[0]], finish, None).sampling_mask
        masks.append(mask.token_ids if mask is not None else None)

    if output_kind == RequestOutputKind.DELTA:
        assert masks == [[support] for support in supports]
    else:
        assert masks == [None, None, supports]


def test_request_output_add_merges_delta_sampling_masks():
    def delta(token_ids, sampling_mask):
        completion = CompletionOutput(
            index=0,
            text="",
            token_ids=token_ids,
            cumulative_logprob=None,
            logprobs=None,
            sampling_mask=sampling_mask,
        )
        return RequestOutput(
            request_id="request",
            prompt=None,
            prompt_token_ids=[1],
            prompt_logprobs=None,
            outputs=[completion],
            finished=False,
        )

    merged = delta([], None)
    merged.add(delta([10], SamplingMask([[10, 11]])), aggregate=True)
    merged.add(delta([20], SamplingMask([[20]])), aggregate=True)

    assert merged.outputs[0].token_ids == [10, 20]
    assert merged.outputs[0].sampling_mask.token_ids == [[10, 11], [20]]


@pytest.mark.skip_global_cleanup
def test_pooling_cache_miss_is_a_request_error_and_batch_continues():
    output_processor = OutputProcessor(tokenizer=None, collect_stats=False)
    requests = [
        EngineCoreRequest(
            request_id=f"request-{idx}-int",
            external_req_id=f"request-{idx}",
            prompt_token_ids=[1, 2],
            mm_features=None,
            arrival_time=0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            sampling_params=None,
            pooling_params=PoolingParams(task="embed"),
        )
        for idx in range(2)
    ]
    for request in requests:
        output_processor.add_request(request, prompt=None)

    processed = output_processor.process_outputs(
        [
            EngineCoreOutput(
                request_id=requests[0].request_id,
                new_token_ids=[],
                finish_reason=FinishReason.ERROR,
                mm_cache_miss_hashes=["missing-hash"],
            ),
            EngineCoreOutput(
                request_id=requests[1].request_id,
                new_token_ids=[],
                pooling_output=torch.tensor([1.0, 2.0]),
                finish_reason=FinishReason.STOP,
            ),
        ]
    )

    assert len(processed.request_outputs) == 2
    failed, succeeded = processed.request_outputs
    assert isinstance(failed, PoolingRequestOutput)
    assert failed.error is not None
    assert failed.error.code == "multimodal_cache_miss"
    assert failed.error.retryable
    assert isinstance(succeeded, PoolingRequestOutput)
    assert succeeded.error is None
    assert torch.equal(succeeded.outputs.data, torch.tensor([1.0, 2.0]))


@pytest.mark.skip_global_cleanup
def test_async_pooling_cache_miss_does_not_fail_output_processor():
    output_processor = OutputProcessor(tokenizer=None, collect_stats=False)
    request = EngineCoreRequest(
        request_id="request-int",
        external_req_id="request",
        prompt_token_ids=[1, 2],
        mm_features=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        sampling_params=None,
        pooling_params=PoolingParams(task="embed"),
    )
    queue = RequestOutputCollector(
        output_kind=RequestOutputKind.FINAL_ONLY,
        request_id=request.request_id,
    )
    output_processor.add_request(request, prompt=None, queue=queue)

    processed = output_processor.process_outputs(
        [
            EngineCoreOutput(
                request_id=request.request_id,
                new_token_ids=[],
                finish_reason=FinishReason.ERROR,
                mm_cache_miss_hashes=["missing-hash"],
            )
        ]
    )

    assert processed.request_outputs == []
    output = queue.get_nowait()
    assert isinstance(output, PoolingRequestOutput)
    assert output.error is not None
    assert output.error.retryable
    assert not output_processor.has_unfinished_requests()


@pytest.mark.parametrize(
    "output_kind", [RequestOutputKind.DELTA, RequestOutputKind.FINAL_ONLY]
)
@pytest.mark.parametrize(
    "steps,expected",
    [
        # Merge adjacent equal labels; A -> B -> A remains three spans.
        (
            [("v7", [10, 11]), ("v7", [12]), ("v8", [13, 14]), ("v7", [15])],
            [("v7", 0, 3), ("v8", 3, 5), ("v7", 5, 6)],
        ),
        # An output without tokens has no spans.
        ([], []),
    ],
)
def test_weight_version_spans(output_kind: RequestOutputKind, steps, expected):
    output_processor = OutputProcessor(tokenizer=None, collect_stats=False)
    queue = RequestOutputCollector(output_kind, request_id="request-0-int")
    request = EngineCoreRequest(
        request_id="request-0-int",
        external_req_id="request-0",
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        sampling_params=SamplingParams(detokenize=False, output_kind=output_kind),
        pooling_params=None,
    )
    output_processor.add_request(request, prompt=None, queue=queue)

    for i, (weight_version, token_ids) in enumerate(steps):
        # Copy: merging deltas extends token lists in place.
        output = EngineCoreOutput(
            request_id="request-0-int", new_token_ids=list(token_ids)
        )
        output_processor.process_outputs([output], weight_version=weight_version)
        if i == 0 and output_kind == RequestOutputKind.DELTA:
            intermediate = queue.get_nowait()
            assert intermediate is not None
            assert isinstance(intermediate.outputs, list)
            assert intermediate.outputs[0].weight_versions is None

    # Unread deltas merge into the abort output without losing spans.
    output_processor.abort_requests(["request-0"], internal=False)
    final = queue.get_nowait()
    assert final is not None and final.finished
    assert isinstance(final.outputs, list)
    assert final.outputs[0].weight_versions == [WeightVersionSpan(*s) for s in expected]


@pytest.mark.parametrize("output_kind", list(RequestOutputKind))
def test_aux_objects_reach_the_final_output(output_kind: RequestOutputKind):
    # Unread outputs merge in the collector; the listing of the final
    # engine output survives the merge.
    output_processor = OutputProcessor(tokenizer=None, collect_stats=False)
    queue = RequestOutputCollector(output_kind, request_id="request-0-int")
    request = EngineCoreRequest(
        request_id="request-0-int",
        external_req_id="request-0",
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        sampling_params=SamplingParams(detokenize=False, output_kind=output_kind),
        pooling_params=None,
    )
    output_processor.add_request(request, prompt=None, queue=queue)
    listing = [("p/g/ab", 0, 3), ("p/g/tail-cd", 3, 4)]
    output_processor.process_outputs(
        [EngineCoreOutput(request_id="request-0-int", new_token_ids=[10])]
    )
    output_processor.process_outputs(
        [
            EngineCoreOutput(
                request_id="request-0-int",
                new_token_ids=[11],
                finish_reason=FinishReason.STOP,
                aux_objects=listing,
            )
        ]
    )
    final = queue.get_nowait()
    assert final is not None and final.finished
    assert isinstance(final.outputs, list)
    assert final.outputs[0].token_ids == [10, 11]
    assert final.outputs[0].aux_objects == listing


@pytest.mark.parametrize("detailed", [False, True])
@pytest.mark.parametrize("stop, reason", [("xxx", "stop"), ("!", "length")])
def test_spec_decode_metrics_accumulate_until_finish(stop, reason, detailed):
    params = SamplingParams(stop=stop, max_tokens=4)
    tokenizer = Tokenizer(models.WordLevel({"prompt": 0, "x": 1}))
    tokenizer.decoder = decoders.Fuse()
    frontend = OutputProcessor(
        TokenizersBackend(tokenizer_object=tokenizer), collect_stats=False
    )
    frontend.add_request(
        EngineCoreRequest(
            request_id="r",
            external_req_id="r",
            prompt_token_ids=[0],
            mm_features=None,
            sampling_params=params,
            pooling_params=None,
            arrival_time=0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        ),
        prompt=None,
    )

    for i, (ids, drafted, verified, accepted) in enumerate(
        [([1], 0, 0, 0), ([1, 1], 3, 2, 1), ([1], 2, 1, 0)]
    ):
        steps = [(drafted, accepted, verified)] if i else []
        step = EngineCoreOutput(
            request_id="r",
            new_token_ids=ids,
            spec_decode_stats=SpecDecodeOutputStats(3, detailed, steps),
            finish_reason=FinishReason.LENGTH if i == 2 else None,
        )
        (out,) = frontend.process_outputs([step]).request_outputs
        assert isinstance(out, RequestOutput)
        (completion,) = out.outputs
        if out.finished:
            break
        assert completion.spec_decode_metrics is None

    assert completion.finish_reason == reason
    assert completion.spec_decode_metrics is not None
    stats = completion.spec_decode_metrics.to_dict()
    assert stats["acceptance_histogram"] == (
        [0, 1, 0, 0] if reason == "stop" else [1, 1, 0, 0]
    )
    assert stats["num_draft_tokens"] == (3 if reason == "stop" else 5)
    assert stats["num_verified_draft_tokens"] == (2 if reason == "stop" else 3)
    if detailed:
        assert stats["per_step_accepted"] == ([1] if reason == "stop" else [1, 0])
        assert stats["per_step_drafted"] == ([3] if reason == "stop" else [3, 2])
        assert stats["per_step_verified"] == ([2] if reason == "stop" else [2, 1])
    else:
        assert "per_step_accepted" not in stats
