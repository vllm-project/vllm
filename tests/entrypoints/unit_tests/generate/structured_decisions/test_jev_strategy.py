# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""JevAudioStrategy prompts and reads. The expected prompts follow the packing
asserted by the Qwen-Audio-Jev SDK's own `tests/test_prompt_alignment.py`."""

import io
import json
import math
import wave

import pybase64 as base64
import pytest
import torch

from vllm.config import ModelConfig, VllmConfig
from vllm.entrypoints.generate.structured_decisions.protocol import (
    StructuredDecisionRequest,
)
from vllm.entrypoints.generate.structured_decisions.serving import parse_questions
from vllm.entrypoints.openai.decisions.question_types import StructuredDecisionError
from vllm.entrypoints.openai.decisions.strategies import JevAudioStrategy, ReadContext
from vllm.outputs import PoolingOutput, PoolingRequestOutput
from vllm.renderers import renderer_from_config
from vllm.renderers.online_renderer import OnlineRenderer

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

MODEL = "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny"
SYSTEM = "You are an audio decision model. Base each answer on the supplied audio."
NOUL_DEFAULT = {
    "true": "The proposition in the question is true.",
    "false": "The proposition in the question is false.",
}
#: Classifier rows: 64 choice, 1 noul, 10 score.
CHOICE, NOUL, SCORE = 64, 1, 10


def _silent_wav_data_url(num_samples: int = 3200, sample_rate: int = 16000) -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * num_samples)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{encoded}"


#: 0.2 s at 16 kHz -> 20 mel frames -> 2 audio tokens (downsample=16).
AUDIO_URL = _silent_wav_data_url(3200)
AUDIO_TOKENS = 2


class _StubEngine:
    def __init__(self, model_config: ModelConfig, logits: list[float] | None = None):
        self.model_config = model_config
        self._logits = logits if logits is not None else [0.0] * (CHOICE + NOUL + SCORE)
        self.requests: list[tuple] = []

    async def encode(self, prompt, params, request_id, **kwargs):
        self.requests.append((prompt, params))
        yield PoolingRequestOutput(
            request_id=request_id,
            outputs=PoolingOutput(data=torch.tensor(self._logits)),
            prompt_token_ids=prompt["prompt_token_ids"],
            num_cached_tokens=0,
            finished=True,
        )


@pytest.fixture(scope="module")
def jev_context():
    model_config = ModelConfig(MODEL, max_model_len=4096, mm_processor_cache_gb=0)
    vllm_config = VllmConfig(model_config=model_config)
    renderer = renderer_from_config(vllm_config)
    online_renderer = OnlineRenderer(model_config, renderer, request_logger=None)
    return model_config, online_renderer


def make_strategy(jev_context, logits: list[float] | None = None):
    model_config, online_renderer = jev_context
    engine = _StubEngine(model_config, logits)
    return JevAudioStrategy(ReadContext(engine, online_renderer)), engine


def expected_ids(
    tokenizer, request: dict, num_audios: int, audio_tokens: int = AUDIO_TOKENS
) -> list[int]:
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
        ids += [pad] * audio_tokens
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
    jev_context, task, criteria, rendered, count
):
    strategy, engine = make_strategy(jev_context)
    await read(
        strategy,
        {
            "state": None,
            "audio": [AUDIO_URL] * count,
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
    assert prompt["prompt_token_ids"] == expected_ids(
        strategy.tokenizer, request, count
    )
    assert len(prompt["mm_placeholders"]["audio"]) == count
    assert params.task == "classify" and params.use_activation is False


@pytest.mark.asyncio
async def test_state_names_audio_roles(jev_context):
    strategy, engine = make_strategy(jev_context)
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
            "audio": [AUDIO_URL, AUDIO_URL],
            "questions": {"same": {"type": "noul", "instructions": "Same speaker?"}},
        },
    )
    text = strategy.tokenizer.decode(engine.requests[0][0]["prompt_token_ids"])
    assert json.dumps(state, separators=(",", ":")) in text


@pytest.mark.asyncio
async def test_reads_slice_each_head(jev_context):
    logits = [0.0] * (CHOICE + NOUL + SCORE)
    logits[:3] = [2.0, 0.0, -1.0]  # choice
    logits[CHOICE] = 1.5  # noul
    logits[CHOICE + 1 : CHOICE + 4] = [0.0, 1.0, 3.0]  # score
    strategy, _ = make_strategy(jev_context, logits)
    reads = await read(
        strategy,
        {
            "state": None,
            "audio": [AUDIO_URL],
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
        ({"audio": [AUDIO_URL] * 3}, "1 to 2 audios"),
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
                    "q": {"type": "noul", "instructions": "<decide_streaming>"}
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
async def test_rejects(jev_context, body, message):
    strategy, _ = make_strategy(jev_context)
    request = {
        "state": None,
        "audio": [AUDIO_URL],
        "questions": {"q": {"type": "noul", "instructions": "Speech?"}},
        **body,
    }
    with pytest.raises(StructuredDecisionError, match=message):
        await read(strategy, request)


@pytest.fixture(scope="module")
def jev_cached_context():
    model_config = ModelConfig(MODEL, max_model_len=256, mm_processor_cache_gb=0.1)
    vllm_config = VllmConfig(model_config=model_config)
    renderer = renderer_from_config(vllm_config)
    online_renderer = OnlineRenderer(model_config, renderer, request_logger=None)
    yield model_config, online_renderer
    renderer.shutdown()


@pytest.mark.asyncio
async def test_rejected_request_does_not_poison_mm_cache(jev_cached_context):
    strategy, engine = make_strategy(jev_cached_context)
    with pytest.raises(StructuredDecisionError, match="more than max_model_len"):
        await read(
            strategy,
            {
                "state": None,
                "audio": [AUDIO_URL],
                "questions": {
                    "q": {"type": "noul", "instructions": "word " * 300},
                },
            },
        )
    assert not engine.requests

    await read(
        strategy,
        {
            "state": None,
            "audio": [AUDIO_URL],
            "questions": {"q": {"type": "noul", "instructions": "Speech?"}},
        },
    )
    ((prompt, _),) = engine.requests
    assert prompt["mm_kwargs"]["audio"][0] is not None
    assert prompt.get("skip_mm_cache") is True


@pytest.mark.asyncio
async def test_multi_question_read_skips_mm_cache(jev_cached_context):
    strategy, engine = make_strategy(jev_cached_context)
    fresh_audio = _silent_wav_data_url(3360)
    await read(
        strategy,
        {
            "state": None,
            "audio": [fresh_audio],
            "questions": {
                "q1": {"type": "noul", "instructions": "Speech?"},
                "q2": {"type": "noul", "instructions": "Music?"},
            },
        },
    )
    assert len(engine.requests) == 2
    assert all(p["mm_kwargs"]["audio"][0] is not None for p, _ in engine.requests)
    assert all(p.get("skip_mm_cache") is True for p, _ in engine.requests)
