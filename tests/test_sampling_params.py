# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import enum
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

import vllm.envs as envs
from vllm import PoolingParams, SamplingParams
from vllm.config.diffusion import DiffusionConfig
from vllm.exceptions import VLLMValidationError
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.utils.diffusion import validate_diffusion_sampling_params
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.engine.llm_engine import LLMEngine


@dataclass(slots=True)
class MockModelConfig:
    is_diffusion: bool = False
    max_logprobs: int = 20
    logits_processors: list | None = None
    return_sampling_mask: bool = False
    max_model_len: int = 2048

    def get_vocab_size(self) -> int:
        return 1024


def _admit(params: SamplingParams, async_scheduling: bool = False) -> None:
    """Run the engine's admission checks for a diffusion model."""
    processor = SimpleNamespace(
        model_config=MockModelConfig(is_diffusion=True),
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(async_scheduling=async_scheduling)
        ),
        speculative_config=None,
        structured_outputs_config=None,
        diffusion_config=DiffusionConfig(canvas_length=8),
        tokenizer=None,
        validate_logits_processors_params=lambda params: None,
        resolve_watermarking=lambda params: False,
    )
    InputProcessor._validate_params(processor, params, ("generate",))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_p": 0.1},
        {"seed": 42},
        {"min_tokens": 5},
        {"logit_bias": {0: 1.0}},
        {"bad_words": ["foo"]},
        {"allowed_token_ids": [0, 1]},
    ],
)
def test_diffusion_rejects_unsupported_params(kwargs: dict):
    params = SamplingParams(**kwargs)
    with pytest.raises(VLLMValidationError, match="not yet supported with diffusion"):
        _admit(params)


def test_diffusion_accepts_default_params():
    _admit(SamplingParams())


@pytest.mark.parametrize("temperature", [0.0, 0.7])
def test_diffusion_accepts_request_temperature(temperature: float):
    _admit(SamplingParams(temperature=temperature))


def test_diffusion_accepts_top_k_top_p():
    _admit(SamplingParams(top_p=0.9, top_k=10))


def test_non_diffusion_models_unaffected():
    params = SamplingParams(temperature=0.7, top_k=10, seed=42)
    params.verify(MockModelConfig(), None, None, None)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_p": 0.1},
        {"logit_bias": {0: 1.0}},
        {"min_p": 0.05, "logit_bias": {1: -1.0}},
    ],
)
def test_spec_decode_accepts_min_p_and_logit_bias(kwargs: dict):
    """min_p and logit_bias are applied to target logits before rejection
    sampling, so a speculative config must not reject the request."""
    params = SamplingParams(**kwargs)
    params.verify(MockModelConfig(), object(), None, None)


@pytest.mark.parametrize("stop", ["END", ["END", "STOP"]])
def test_stop_strings_require_tokenizer(stop):
    with pytest.raises(VLLMValidationError, match="stop strings require") as exc:
        SamplingParams(stop=stop).verify(MockModelConfig(), None, None, None)
    assert exc.value.parameter == "stop"


def test_trace_replay_accepts_stop_strings_without_tokenizer():
    """Trace replay disables stop strings, so they need no tokenizer."""
    params = SamplingParams(stop="END", trace_decode_token_ids=[1, 2, 3])
    params.verify(MockModelConfig(), None, None, None)


def test_verify_leaves_logits_processors_to_admission():
    """verify() is runner-agnostic; LP validation lives in the admission
    layer, so an unimportable FQCN must not fail verify()."""
    SamplingParams().verify(
        MockModelConfig(logits_processors=["no.such:Cls"]), None, None, None
    )


def _verify_diffusion(params: SamplingParams, canvas_length: int | None = None):
    model_config = MockModelConfig(is_diffusion=True)
    params.verify(model_config, None, None, None)
    validate_diffusion_sampling_params(
        params,
        canvas_length=canvas_length,
        vocab_size=model_config.get_vocab_size(),
    )


def test_diffusion_extra_args_are_validated_without_a_served_canvas():
    # No --diffusion-config: the canvas is unknown, the ids are still checked
    # and a read-only request is still normalised.
    params = SamplingParams(
        max_tokens=64,
        extra_args={"diffusion_seed_canvas": [0, 1], "diffusion_read_only": True},
    )
    _verify_diffusion(params, canvas_length=None)
    assert params.ignore_eos is True

    bad = SamplingParams(extra_args={"diffusion_seed_canvas": [0, 10**9]})
    with pytest.raises(VLLMValidationError, match="ids must be in"):
        _verify_diffusion(bad, canvas_length=None)


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize(
    "extra_args",
    [
        {},
        {"diffusion_canvas_length": None},
        {"diffusion_canvas_length": 4},
        {"diffusion_canvas_length": 8},
    ],
)
def test_diffusion_canvas_width_is_accepted_with_either_scheduler(
    async_scheduling, extra_args
):
    _admit(SamplingParams(extra_args=extra_args), async_scheduling=async_scheduling)


@pytest.mark.parametrize(
    "extra_args, match",
    [
        ({"diffusion_seed_canvas": "abc"}, "list of token ids"),
        ({"diffusion_seed_canvas": [1, 2.5]}, "list of token ids"),
        ({"diffusion_seed_canvas": [1, True]}, "list of token ids"),
        ({"diffusion_seed_canvas": [0, 1024]}, r"in \[0, 1024\)"),
        ({"diffusion_seed_canvas": [0, -1]}, r"in \[0, 1024\)"),
        ({"diffusion_max_steps": 0}, "positive integer"),
        ({"diffusion_max_steps": "1"}, "positive integer"),
        ({"diffusion_max_steps": True}, "positive integer"),
        ({"diffusion_read_only": "yes"}, "boolean"),
        ({"diffusion_read_only": 2}, "boolean"),
        ({"diffusion_pinned": "0,1"}, "list of canvas positions"),
        ({"diffusion_pinned": [0, True]}, "list of canvas positions"),
        ({"diffusion_pinned": [0]}, "needs a diffusion_seed_canvas"),
    ],
)
def test_diffusion_rejects_bad_extra_args(extra_args: dict, match: str):
    with pytest.raises(VLLMValidationError, match=match):
        _verify_diffusion(SamplingParams(extra_args=extra_args))


@pytest.mark.parametrize("flag", [True, 1])
def test_diffusion_constrained_needs_logprob_token_ids(flag):
    bad = SamplingParams(extra_args={"diffusion_constrained": flag})
    with pytest.raises(VLLMValidationError, match="needs logprob_token_ids"):
        _verify_diffusion(bad)

    ok = SamplingParams(
        logprob_token_ids=[3, 5], extra_args={"diffusion_constrained": flag}
    )
    _verify_diffusion(ok)

    # An unset or false flag needs no ids.
    _verify_diffusion(SamplingParams(extra_args={"diffusion_constrained": False}))
    _verify_diffusion(SamplingParams(extra_args={"diffusion_constrained": 0}))


@pytest.mark.parametrize("value", ["yes", 2, [1]])
def test_diffusion_constrained_must_be_a_bool(value):
    params = SamplingParams(extra_args={"diffusion_constrained": value})
    with pytest.raises(VLLMValidationError, match="must be a boolean"):
        _verify_diffusion(params)


def test_diffusion_seed_canvas_must_fill_the_canvas():
    params = SamplingParams(extra_args={"diffusion_seed_canvas": [0] * 7})
    with pytest.raises(VLLMValidationError, match="exactly 8 ids, got 7"):
        _verify_diffusion(params, canvas_length=8)
    # Without the served diffusion config the canvas length is unknown.
    _verify_diffusion(params)


@pytest.mark.parametrize("max_tokens, expected", [(100, 8), (5, 5), (None, 8)])
@pytest.mark.parametrize("flag", [True, 1])
def test_diffusion_read_only_ends_after_one_canvas(max_tokens, expected, flag):
    params = SamplingParams(
        max_tokens=max_tokens, extra_args={"diffusion_read_only": flag}
    )
    _verify_diffusion(params, canvas_length=8)
    assert params.max_tokens == expected
    assert params.ignore_eos


@pytest.mark.parametrize(
    "width, match",
    [
        (0, "positive integer"),
        ("4", "positive integer"),
        (True, "positive integer"),
        (9, "no larger"),
    ],
)
def test_diffusion_rejects_bad_canvas_length(width, match):
    with pytest.raises(VLLMValidationError, match=match):
        _verify_diffusion(
            SamplingParams(extra_args={"diffusion_canvas_length": width}),
            canvas_length=8,
        )


def test_diffusion_canvas_length_sizes_the_seed_and_the_read():
    params = SamplingParams(
        max_tokens=100,
        extra_args={
            "diffusion_canvas_length": 4,
            "diffusion_seed_canvas": [1, 2, 3, 4],
            "diffusion_read_only": True,
        },
    )
    _verify_diffusion(params, canvas_length=8)
    assert params.max_tokens == 4

    params = SamplingParams(
        extra_args={"diffusion_canvas_length": 4, "diffusion_seed_canvas": [0] * 8}
    )
    with pytest.raises(VLLMValidationError, match="exactly 4 ids, got 8"):
        _verify_diffusion(params, canvas_length=8)


def test_diffusion_pinned_positions_stay_inside_the_canvas():
    seed = [0] * 8
    with pytest.raises(VLLMValidationError, match="inside the canvas"):
        _verify_diffusion(
            SamplingParams(
                extra_args={"diffusion_seed_canvas": seed, "diffusion_pinned": [7, 8]}
            ),
            canvas_length=8,
        )
    with pytest.raises(VLLMValidationError, match="inside the canvas"):
        _verify_diffusion(
            SamplingParams(
                extra_args={"diffusion_seed_canvas": seed, "diffusion_pinned": [-1]}
            )
        )
    # A narrower request canvas bounds the positions.
    with pytest.raises(VLLMValidationError, match="inside the canvas"):
        _verify_diffusion(
            SamplingParams(
                extra_args={
                    "diffusion_canvas_length": 4,
                    "diffusion_seed_canvas": seed[:4],
                    "diffusion_pinned": [4],
                }
            ),
            canvas_length=8,
        )


def test_diffusion_accepts_extra_args():
    params = SamplingParams(
        extra_args={
            "diffusion_seed_canvas": list(range(8)),
            "diffusion_pinned": [0, 1, 7],
            "diffusion_max_steps": 4,
            "diffusion_read_only": True,
        }
    )
    _verify_diffusion(params, canvas_length=8)


@pytest.mark.parametrize("value", [-(2**63) - 1, 2**64])
def test_extra_args_rejects_nested_integer_overflow(value):
    """Reject extension values before they reach the engine transport."""
    with pytest.raises(VLLMValidationError, match="extra_args integers"):
        SamplingParams(extra_args={"ec_transfer_params": {"nested": [{"x": value}]}})


@pytest.mark.parametrize("value", [-(2**63), 2**63 - 1, 2**63, 2**64 - 1, True])
def test_extra_args_accepts_messagepack_integer_boundaries(value):
    extra_args = {"kv_transfer_params": {"nested": [{"x": value}]}}
    assert SamplingParams(extra_args=extra_args).extra_args == extra_args


def test_extra_args_preserves_custom_objects_and_shared_containers():
    custom = object()
    shared = [custom, (None, "value", 1.5)]
    extra_args = {"first": shared, "second": shared}
    params = SamplingParams(extra_args=extra_args)
    assert params.extra_args is not None
    assert params.extra_args["first"][0] is custom
    assert params.extra_args["first"] is params.extra_args["second"]


def _input_processor(
    *, multiprocess_mode: bool = True, generation_config: dict | None = None
) -> InputProcessor:
    model_config = Mock(
        max_model_len=2048,
        max_logprobs=20,
        logits_processors=None,
        is_diffusion=False,
        return_sampling_mask=False,
        supports_multimodal_inputs=False,
        enable_trace_replay=False,
    )
    model_config.get_vocab_size.return_value = 1024
    model_config.try_get_generation_config.return_value = generation_config or {}
    config = Mock(
        model_config=model_config,
        speculative_config=None,
        structured_outputs_config=None,
        watermark_config=None,
    )
    config.aux_output_config.object_key_prefix = None
    config.cache_config.kv_sharing_fast_prefill = False
    config._check_supports_watermarking.return_value = False
    renderer = Mock(tokenizer=None)
    renderer.get_eos_token_id.return_value = None
    return InputProcessor(
        config, renderer, mm_registry=Mock(), multiprocess_mode=multiprocess_mode
    )


def _process_inputs(params: SamplingParams | PoolingParams, **kwargs):
    prompt = {"type": "token", "prompt_token_ids": [1, 2, 3]}
    return _input_processor(**kwargs).process_inputs(
        "req", prompt, params, ("generate", "plugin")
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n": True},
        {"max_tokens": 2.5},
        {"max_tokens": True},
        {"seed": 1.5},
        {"stop_token_ids": [True]},
        {"routed_experts_prompt_start": 1.5},
    ],
)
def test_params_the_engine_cannot_decode_are_rejected(kwargs: dict):
    """The engine decodes params with msgspec, so a value that passed
    construction but fails that decode made LLM.generate() hang (#60998)."""
    with pytest.raises(VLLMValidationError, match="Expected `int"):
        _process_inputs(SamplingParams(**kwargs))


def test_stop_token_ids_are_checked_after_eos_ids_are_merged():
    """The model's EOS IDs are added to the request-local stop_token_ids, and
    the engine decodes that merged list."""
    params = SamplingParams(stop_token_ids=list(range(envs.VLLM_MAX_STOP_TOKEN_IDS)))
    with pytest.raises(VLLMValidationError, match="Too many stop_token_ids"):
        _process_inputs(params, generation_config={"eos_token_id": [1000, 1001]})


def test_int_enum_values_are_accepted():
    class Limit(enum.IntEnum):
        TOKENS = 8

    request = _process_inputs(
        SamplingParams(max_tokens=Limit.TOKENS, top_k=Limit.TOKENS)
    )
    assert request.sampling_params.max_tokens == 8


def test_prompt_logprob_token_ids_as_nested_lists_are_accepted():
    request = _process_inputs(
        SamplingParams(prompt_logprob_token_ids=[[1, 2], [3, -1]])
    )
    assert request.sampling_params.prompt_logprob_token_ids.shape == (2, 2)


def test_params_subclass_is_checked_against_the_engine_schema():
    """EngineCoreRequest declares SamplingParams, so a subclass field that
    msgspec cannot build a decoder for must not fail the request."""

    class TaggedParams(SamplingParams):
        tags: list[int] | list[str] | None = None

    request = _process_inputs(TaggedParams(max_tokens=4, tags=["a"]))
    assert request.sampling_params.tags == ["a"]


def test_in_process_engine_params_are_not_serialized():
    """An in-process engine receives the params object itself, so values that
    msgpack cannot encode must still reach it."""
    doc_id = 2**127
    request = _process_inputs(
        PoolingParams(task="plugin", extra_kwargs={"doc_id": doc_id}),
        multiprocess_mode=False,
    )
    assert request.pooling_params.extra_kwargs == {"doc_id": doc_id}
    request = _process_inputs(
        SamplingParams(extra_args={"custom": object()}), multiprocess_mode=False
    )
    assert "custom" in request.sampling_params.extra_args


@pytest.mark.parametrize("engine_cls", [LLMEngine, AsyncLLM])
@pytest.mark.parametrize(
    ("pooling_params", "match"),
    [(None, "Expected `int"), (PoolingParams(), "both")],
    ids=["wire_params", "both_params"],
)
def test_prebuilt_request_params_are_checked(engine_cls, pooling_params, match):
    """A prebuilt EngineCoreRequest skips process_inputs() but its params are
    decoded by the engine all the same."""
    engine = object.__new__(engine_cls)
    engine.input_processor = _input_processor()
    engine.vllm_config = engine.input_processor.vllm_config
    engine.output_processor = Mock()
    engine.output_handler = None
    engine.engine_core = Mock(add_request_async=AsyncMock())
    engine.engine_core.resources.engine_dead = False
    request = EngineCoreRequest(
        request_id="req",
        prompt_token_ids=[1, 2, 3],
        mm_features=[
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier="img",
                mm_position=PlaceholderRange(offset=0, length=1),
            )
        ],
        sampling_params=SamplingParams(max_tokens=2.5),
        pooling_params=pooling_params,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )

    with pytest.raises(VLLMValidationError, match=match):
        result = engine.add_request("req", request, request.params)
        if asyncio.iscoroutine(result):
            asyncio.run(result)
    engine.output_processor.add_request.assert_not_called()
    queue = engine.input_processor.renderer.queue_mm_cache_invalidations
    queue.assert_called_once_with(["img"])


@pytest.mark.parametrize(
    "start,end",
    [
        (None, None),
        (None, 0),
        (None, 19),
        (0, None),
        (7, None),
        (7, 19),
        (7, 7),
        (7, 0),
    ],
)
def test_aux_output_bounds_survive_sampling_params_serialization(start, end):
    """Scalar bounds retain defaults and opt-out values through engine transport."""
    import msgspec

    params = SamplingParams.from_optional(aux_output_start=start, aux_output_end=end)
    decoded = msgspec.msgpack.decode(
        msgspec.msgpack.encode(params), type=SamplingParams
    )
    assert (decoded.aux_output_start, decoded.aux_output_end) == (start, end)
    decoded_json = msgspec.json.decode(
        msgspec.json.encode({"aux_output_start": start, "aux_output_end": end}),
        type=SamplingParams,
    )
    assert (decoded_json.aux_output_start, decoded_json.aux_output_end) == (start, end)


@pytest.mark.parametrize(
    "start,end",
    [(-1, 2), (3, 2), (True, 4), (0, 1.5), (None, -1), (0, False), ("bad", None)],
)
def test_aux_output_bounds_reject_invalid_values(start, end):
    with pytest.raises(VLLMValidationError, match="aux_output_(start|end)"):
        SamplingParams(aux_output_start=start, aux_output_end=end)
