# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""JevAudioStrategy prompts and reads. The expected prompts follow the packing
asserted by the Qwen-Audio-Jev SDK's own `tests/test_prompt_alignment.py`."""

import json
import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.engine.protocol import EngineClient
from vllm.entrypoints.generate.structured_decisions.protocol import (
    StructuredDecisionRequest,
)
from vllm.entrypoints.generate.structured_decisions.serving import parse_questions
from vllm.entrypoints.openai.decisions.question_types import StructuredDecisionError
from vllm.entrypoints.openai.decisions.strategies import JevAudioStrategy, ReadContext
from vllm.model_executor.models.qwen_audio_jev import (
    jev_audio_token_count,
    jev_log_mel,
)
from vllm.tokenizers import get_tokenizer

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

MODEL = "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny"
SYSTEM = "You are an audio decision model. Base each answer on the supplied audio."
NOUL_DEFAULT = {
    "true": "The proposition in the question is true.",
    "false": "The proposition in the question is false.",
}
#: Classifier rows: 64 choice, 1 noul, 10 score.
CHOICE, NOUL, SCORE = 64, 1, 10


@pytest.fixture(scope="module")
def tokenizer():
    return get_tokenizer(MODEL)


def make_strategy(tokenizer, logits: list[float] | None = None):
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(max_choice_options=CHOICE, max_score_levels=SCORE),
        max_model_len=4096,
        get_multimodal_config=lambda: SimpleNamespace(media_io_kwargs={}),
    )
    engine = MagicMock(spec=EngineClient)
    engine.model_config = model_config
    engine.requests = []

    async def encode(prompt, params, request_id, **kwargs):
        engine.requests.append((prompt, params))
        data = torch.tensor(logits if logits is not None else [0.0] * 75)
        yield SimpleNamespace(error=None, outputs=SimpleNamespace(data=data))

    engine.encode = encode

    async def process(prompt, arrival_time):
        # The processor's expansion of each `<|audio_pad|>` is not tested here.
        return {"type": "multimodal", **prompt}

    renderer = SimpleNamespace(
        get_tokenizer=lambda: tokenizer, process_for_engine_async=process
    )
    context = ReadContext(engine, SimpleNamespace(renderer=renderer))
    strategy = JevAudioStrategy(context)

    async def fetch(url):
        return (torch.zeros(16000).numpy(), 16000)

    strategy.__dict__["_connector"] = SimpleNamespace(fetch_audio_async=fetch)
    return strategy, engine


def expected_ids(tokenizer, request: dict, num_audios: int) -> list[int]:
    prefix = (
        "<|im_start|>system\n"
        + SYSTEM
        + "\n\n"
        + json.dumps(request, ensure_ascii=False, separators=(",", ":"))
        + "<|im_end|>\n<|im_start|>user\n"
    )
    pad = tokenizer.get_vocab()["<|audio_pad|>"]
    ids = tokenizer.encode(prefix, add_special_tokens=False)
    for _ in range(num_audios):
        ids += tokenizer.encode("<|audio_start|>", add_special_tokens=False)
        ids += [pad]
        ids += tokenizer.encode("<|audio_end|>", add_special_tokens=False)
    return ids + tokenizer.encode("<decide>", add_special_tokens=False)


async def read(strategy, body: dict):
    request = StructuredDecisionRequest(**body)
    questions = parse_questions(request, strategy.limits())
    return await strategy.read(
        questions,
        request.instructions,
        strategy.render_state(request.state),
        request_id="r",
        chat_template_kwargs=None,
        lora_request=None,
        priority=0,
        media={"audio": request.audio or []},
    )


CASES = [
    ("choice", {"B": "bird", "A": None}, {"B": "bird", "A": None}),
    ("noul", {"true": "Same", "false": "Different"}, None),
    ("noul", None, NOUL_DEFAULT),
    ("score", ["low", "high"], ["low", "high"]),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("task,criteria,rendered", CASES)
@pytest.mark.parametrize("count", [1, 2])
async def test_prompt_matches_reference_packing(
    tokenizer, task, criteria, rendered, count
):
    strategy, engine = make_strategy(tokenizer)
    await read(
        strategy,
        {
            "state": None,
            "audio": [f"file:///a{i}.wav" for i in range(count)],
            "questions": {
                "q1": {"type": task, "instructions": "Question?", "criteria": criteria}
            },
        },
    )
    request = {
        "state": {
            "audio": [{"id": f"audio_{i}", "role": "input"} for i in range(count)]
        },
        "model": "qwen-audio-jev",
        "questions": {
            "q1": {
                "type": task,
                "instructions": "Question?",
                "criteria": criteria if rendered is None else rendered,
            }
        },
    }
    ((prompt, params),) = engine.requests
    assert prompt["prompt_token_ids"] == expected_ids(tokenizer, request, count)
    assert len(prompt["multi_modal_data"]["audio"]) == count
    assert params.task == "classify" and params.use_activation is False


@pytest.mark.asyncio
async def test_state_names_audio_roles(tokenizer):
    strategy, engine = make_strategy(tokenizer)
    state = {
        "audio": [
            {"id": "audio_0", "role": "reference"},
            {"id": "audio_1", "role": "comparison"},
        ]
    }
    await read(
        strategy,
        {
            "state": state,
            "audio": ["file:///a.wav", "file:///b.wav"],
            "questions": {"same": {"type": "noul", "instructions": "Same speaker?"}},
        },
    )
    text = strategy.tokenizer.decode(engine.requests[0][0]["prompt_token_ids"])
    assert json.dumps(state, separators=(",", ":")) in text


@pytest.mark.asyncio
async def test_reads_slice_each_head(tokenizer):
    logits = [0.0] * 75
    logits[:3] = [2.0, 0.0, -1.0]  # choice
    logits[CHOICE] = 1.5  # noul
    logits[CHOICE + 1 : CHOICE + 4] = [0.0, 1.0, 3.0]  # score
    strategy, _ = make_strategy(tokenizer, logits)
    reads = await read(
        strategy,
        {
            "state": None,
            "audio": ["file:///a.wav"],
            "questions": {
                "c": {
                    "type": "choice",
                    "instructions": "Which?",
                    "criteria": {"x": None, "y": None, "z": None},
                },
                "n": {"type": "noul", "instructions": "Speech?"},
                "s": {
                    "type": "score",
                    "instructions": "Quality?",
                    "criteria": ["bad", "ok", "good"],
                },
            },
        },
    )

    def softmax(v):
        e = [math.exp(x) for x in v]
        return [x / sum(e) for x in e]

    assert reads[0].probs == pytest.approx(softmax([2.0, 0.0, -1.0]))
    true = 1 / (1 + math.exp(-1.5))
    assert reads[1].probs == pytest.approx([true, 1 - true])
    assert reads[2].probs == pytest.approx(softmax([0.0, 1.0, 3.0]))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body,message",
    [
        ({"audio": []}, "1 to 2 audios"),
        ({"audio": ["file:///a"] * 3}, "1 to 2 audios"),
        ({"state": "some text"}, "state is null"),
        ({"state": {"audio": [{"id": "a", "role": []}]}}, "state is null"),
        (
            {"state": {"audio": [{"id": "audio_0", "role": "input"}] * 2}},
            "names 2 audios",
        ),
        ({"instructions": "Be careful."}, "takes no instructions"),
        (
            {
                "questions": {
                    "q": {
                        "type": "choice",
                        "instructions": "<decide>",
                        "criteria": {"a": None, "b": None},
                    }
                }
            },
            "decision tokens",
        ),
        (
            {
                "questions": {
                    "q": {
                        "type": "noul",
                        "instructions": "X?",
                        "criteria": {"true": "yes"},
                    }
                }
            },
            "describe both",
        ),
    ],
)
async def test_rejects(tokenizer, body, message):
    strategy, _ = make_strategy(tokenizer)
    request = {
        "state": None,
        "audio": ["file:///a.wav"],
        "questions": {"q": {"type": "noul", "instructions": "Speech?"}},
        **body,
    }
    with pytest.raises(StructuredDecisionError, match=message):
        await read(strategy, request)


def test_audio_token_count_follows_windows():
    # 60 s windows of 6000 frames; the tail rounds up.
    assert jev_audio_token_count(6000, 8, 6000) == 750
    assert jev_audio_token_count(6000 * 2 + 1234, 8, 6000) == 1655
    assert jev_audio_token_count(500, 16, 6000) == 32


def test_log_mel_shape_and_floor():
    filters = torch.rand(128, 201)
    mel = jev_log_mel(torch.randn(16000) * 0.1, filters)
    assert mel.shape == (100, 128)
    # The dynamic range is floored 8 decades below the clip's maximum.
    assert (mel.max() - mel.min()) * 4 <= 8.0 + 1e-4
