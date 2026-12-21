# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check Strands Decider reads against the prompts of its reference runtime."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from starlette.datastructures import State

from vllm.config import ModelConfig, VllmConfig
from vllm.engine.protocol import EngineClient
from vllm.entrypoints.generate.structured_decisions.protocol import (
    StructuredDecisionRequest,
)
from vllm.entrypoints.generate.structured_decisions.serving import parse_questions
from vllm.entrypoints.openai.decisions.protocol import DecisionRequest
from vllm.entrypoints.openai.decisions.question_types import (
    LABELS,
    StructuredDecisionError,
)
from vllm.entrypoints.openai.decisions.state import init_decisions_state
from vllm.entrypoints.openai.decisions.strategies import (
    ReadContext,
    StrandsDeciderStrategy,
)
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.outputs import PoolingOutput, PoolingRequestOutput
from vllm.renderers.hf import HfRenderer
from vllm.tokenizers import get_tokenizer
from vllm.v1.core.sched.prefix_lm_scheduler import prefix_lm_salt

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

MODEL = "StrandsAgents/strands-decider-E2B-gemma4-v2-2611"
#: The revision whose tokenizer.json rendered the goldens.
REVISION = "eca68159a790d1e7ff93559d166dc3fbe24d5975"
GOLDENS = {
    case["case"]: case
    for case in json.loads(
        (Path(__file__).parent / "strands_decider_render_goldens.json").read_text()
    )["cases"]
}
TEXT_CASES = [c for c in GOLDENS.values() if "images" not in c["request"]]
IMAGE_CASES = [c for c in GOLDENS.values() if "images" in c["request"]]
#: A to IV without GZ, which Gemma 4's tokenizer splits into two tokens.
CODES = [*LABELS, *(a + b for a in LABELS for b in LABELS)][:256]
CODES.remove("GZ")
DECISION_CONFIG = {
    "interface": "strands-decider",
    "format_version": 1,
    "prompt": "strands-chat",
    "inputs": ["text", "image"],
    "codes": CODES,
}


@pytest.fixture(scope="module")
def tokenizer():
    return get_tokenizer(MODEL, revision=REVISION)


def scores(probs: tuple[float, ...]) -> torch.Tensor:
    """255 code scores whose first codes have softmax `probs`. Every later code
    would win if a read did not keep only its question's codes."""
    out = torch.full((255,), 100.0)
    out[: len(probs)] = torch.tensor(probs).log()
    return out


def make_strategy(
    tokenizer,
    model_config=None,
    renderer=None,
    *,
    probs=(0.5, 0.5),
    multimodal=False,
    **decision,
):
    if model_config is None:
        model_config = SimpleNamespace(
            architecture="StrandsDeciderForSequenceClassification",
            hf_config=SimpleNamespace(),
            max_model_len=32768,
            supports_multimodal_inputs=multimodal,
        )
    model_config.hf_config.decision_config = DECISION_CONFIG | decision
    engine = MagicMock(spec=EngineClient)
    engine.errored = False
    engine.model_config = model_config

    async def encode(prompt, params, request_id, **kwargs):
        # The engine finds the state cached.
        cached = params.extra_kwargs["prefix_lm_len"]
        ids = prompt["prompt_token_ids"]
        yield PoolingRequestOutput(
            request_id, PoolingOutput(scores(probs)), ids, cached, True
        )

    engine.encode.side_effect = encode
    if renderer is None:
        info = SimpleNamespace(get_default_image_soft_tokens=lambda: 280)
        renderer = SimpleNamespace(
            get_tokenizer=lambda: tokenizer,
            get_mm_processor=lambda: SimpleNamespace(info=info),
        )
    context = ReadContext(engine, SimpleNamespace(renderer=renderer))
    return StrandsDeciderStrategy(context), engine


async def read(strategy, request: StructuredDecisionRequest):
    questions = parse_questions(request, strategy.limits())
    reads = await strategy.read(
        questions,
        request.instructions,
        strategy.render_state(request.state),
        request_id="r",
        chat_template_kwargs=request.chat_template_kwargs,
        lora_request=None,
        priority=0,
        cache_salt=request.cache_salt,
        media={"image": request.images} if request.images else None,
    )
    return questions, reads


def assert_reads_match(engine, case, cache_salt=None):
    """Each read is the reference's prompt, and its prefix is the reference's
    state, so the read attends to the state as the reference does."""
    state = case["state_ids"]
    calls = engine.encode.call_args_list
    assert len(calls) == len(case["question_ids"])
    for call, question in zip(calls, case["question_ids"].values()):
        prompt, params = call.args[:2]
        assert prompt["prompt_token_ids"] == state + question
        assert prompt["cache_salt"] == prefix_lm_salt(state, cache_salt)
        assert params.task == "classify" and params.use_activation is False
        assert params.extra_kwargs == {"prefix_lm_len": case["state_len"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", TEXT_CASES, ids=lambda c: c["case"])
async def test_reads_match_the_reference(tokenizer, case):
    strategy, engine = make_strategy(tokenizer)
    request = StructuredDecisionRequest(**case["request"], cache_salt="salt")
    await read(strategy, request)
    assert_reads_match(engine, case, "salt")


@pytest.fixture(scope="module")
def gemma4_config():
    # The base model's processor, on a server that asks for fewer soft tokens
    # per image than the checkpoint has.
    model_config = ModelConfig(
        model="google/gemma-4-E2B-it", mm_processor_kwargs={"max_soft_tokens": 70}
    )
    return VllmConfig(model_config=model_config)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", IMAGE_CASES, ids=lambda c: c["case"])
async def test_images_expand_at_the_checkpoint_budget(tokenizer, gemma4_config, case):
    renderer = HfRenderer(gemma4_config, tokenizer)
    strategy, engine = make_strategy(tokenizer, gemma4_config.model_config, renderer)
    assert strategy.modalities == frozenset({"image"})
    assert strategy.max_soft_tokens == 280
    request = dict(case["request"])
    request["images"] = [
        i if i.startswith("data:") else f"data:image;base64,{i}"
        for i in request["images"]
    ]
    await read(strategy, StructuredDecisionRequest(**request))
    renderer.shutdown()
    # Each image is `<|image>`, a soft token per 48 by 48 pixels of the image
    # resized to at most 280 of them, then `<image|>`.
    assert_reads_match(engine, case)


@pytest.mark.parametrize(
    "inputs,multimodal,modalities",
    [
        (["text", "image"], True, {"image"}),
        (["text", "image"], False, set()),
        (["text"], True, set()),
    ],
)
def test_takes_images_when_the_checkpoint_and_server_do(
    tokenizer, inputs, multimodal, modalities
):
    strategy, _ = make_strategy(tokenizer, inputs=inputs, multimodal=multimodal)
    assert strategy.modalities == modalities


@pytest.mark.asyncio
async def test_reads_take_the_softmax_of_the_question_codes(tokenizer):
    strategy, engine = make_strategy(tokenizer, probs=(0.25, 0.75, 0.0))
    case = GOLDENS["support_ticket"]
    _, reads = await read(strategy, StructuredDecisionRequest(**case["request"]))
    # A noul's codes are false, then true, and its options are yes, then no.
    assert reads[0].probs == pytest.approx([0.75, 0.25])
    assert reads[1].probs == pytest.approx([0.25, 0.75, 0.0])
    assert reads[2].probs == pytest.approx([0.25, 0.75, 0.0])
    prompts = [c.args[0]["prompt_token_ids"] for c in engine.encode.call_args_list]
    assert [r.input_tokens for r in reads] == [len(p) for p in prompts]
    assert [r.cached_tokens for r in reads] == [case["state_len"]] * 3


@pytest.mark.asyncio
async def test_decisions_api_reads_the_systemone_prompt(tokenizer):
    """/v1/decisions sends its input unstripped. This input's trailing newlines
    and the newline that ends the state's text would encode as one token, so
    the strategy strips the input as the reference strips a state."""
    case = GOLDENS["support_ticket"]
    assert len(tokenizer.encode("\n\n\n", add_special_tokens=False)) == 1
    strategy, engine = make_strategy(tokenizer)
    engine.renderer = engine.input_processor = None
    state = State()
    state.online_renderer = strategy.context.online_renderer
    state.openai_serving_models = OpenAIServingModels(
        engine, [BaseModelPath(name=MODEL, model_path=MODEL)]
    )
    init_decisions_state(engine, state, None, ("classify",))
    teams = {
        "billing": "payments, invoices, payouts",
        "technical": "bugs, outages, API errors",
        "sales": "pricing and upgrades",
    }
    request = DecisionRequest(
        model=MODEL,
        input=case["request"]["state"] + "\n\n",
        questions=[
            {"type": "predicate", "instructions": "Does this convey urgency?"},
            {
                "type": "choice",
                "instructions": "Which team should handle this?",
                "choices": [{"value": v, "description": d} for v, d in teams.items()],
            },
            {
                "type": "score",
                "instructions": "How frustrated is the writer?",
                "levels": [{"label": x} for x in ("Calm", "Frustrated", "Very angry")],
            },
        ],
    )
    await state.openai_serving_decisions.create_decisions(request)
    assert_reads_match(engine, case)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra",
    [
        {"instructions": "Be strict."},
        {"chat_template_kwargs": {"enable_thinking": False}},
        # A score has at most 10 levels, as in training.
        {"questions": {"s": {"type": "score", "criteria": list("0123456789X")}}},
    ],
)
async def test_refuses_untrained_prompt_options(tokenizer, extra):
    strategy, engine = make_strategy(tokenizer)
    request = {**GOLDENS["support_ticket"]["request"], **extra}
    with pytest.raises(StructuredDecisionError):
        await read(strategy, StructuredDecisionRequest(**request))
    engine.encode.assert_not_called()


@pytest.mark.asyncio
async def test_refuses_a_prompt_longer_than_max_model_len(tokenizer):
    case = GOLDENS["empty_state_quiz"]
    strategy, engine = make_strategy(tokenizer)
    (question,) = case["question_ids"].values()
    strategy.max_model_len = case["state_len"] + len(question) - 1
    with pytest.raises(StructuredDecisionError, match="max_model_len"):
        await read(strategy, StructuredDecisionRequest(**case["request"]))
    engine.encode.assert_not_called()


def test_refuses_an_unknown_prompt(tokenizer):
    with pytest.raises(ValueError, match="unknown decision prompt"):
        make_strategy(tokenizer, prompt="strands-plain")
