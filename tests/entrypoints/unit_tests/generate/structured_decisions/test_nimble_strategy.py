# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import math
import string
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from vllm.entrypoints.openai.decisions import nimble
from vllm.entrypoints.openai.decisions.question_types import (
    StructuredDecisionError,
    build_question,
)
from vllm.entrypoints.openai.decisions.strategies import (
    NextTokenStrategy,
    NimbleStrategy,
    ReadContext,
    select_read_strategy,
)
from vllm.v1.utils import _decisions_read_strategy

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


class FakeTokenizer:
    """Minimal byte/code tokenizer supporting single-token A..Z and AA.. codes."""

    def __init__(self, codes: list[str]):
        self.all_special_tokens = ["<|im_start|>", "<|im_end|>"]
        self.all_special_ids = [1, 2]
        self._code_to_id = {c: 100 + i for i, c in enumerate(codes)}
        self._codes = sorted(codes, key=len, reverse=True)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        assert not tokenize
        assert add_generation_prompt
        assert not enable_thinking
        parts = [
            f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
        ]
        return "".join(parts) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            if text.startswith("<|im_start|>", i):
                ids.append(1)
                i += len("<|im_start|>")
                continue
            if text.startswith("<|im_end|>", i):
                ids.append(2)
                i += len("<|im_end|>")
                continue
            matched = False
            for code in self._codes:
                if text.startswith(code, i) and i + len(code) == len(text):
                    ids.append(self._code_to_id[code])
                    i += len(code)
                    matched = True
                    break
            if not matched:
                ids.append(1000 + ord(text[i]))
                i += 1
        return ids


def _make_codes(n: int = 35) -> tuple[list[str], list[int]]:
    codes = list(string.ascii_uppercase)
    for a in string.ascii_uppercase:
        for b in string.ascii_uppercase:
            if len(codes) >= n:
                break
            codes.append(a + b)
        if len(codes) >= n:
            break
    return codes, [100 + i for i in range(len(codes))]


def _write_checkpoint(
    tmp_path: Path,
    *,
    codes: list[str] | None = None,
    token_ids: list[int] | None = None,
    max_length: int = 8192,
    temperature: float | None = None,
) -> Path:
    if codes is None or token_ids is None:
        codes, token_ids = _make_codes(35)
    contract = {
        "task": nimble.TASK,
        "max_length": max_length,
        "max_choices": len(codes),
        "candidate_codes": codes,
        "candidate_token_ids": token_ids,
        "system_prompt": nimble.DEFAULT_SYSTEM_PROMPT,
        "wide_system_prompt": nimble.DEFAULT_WIDE_SYSTEM_PROMPT,
    }
    (tmp_path / nimble.CONTRACT_FILE).write_text(json.dumps(contract), encoding="utf-8")
    if temperature is not None:
        (tmp_path / nimble.TEMPERATURE_FILE).write_text(
            json.dumps({"temperature": temperature}), encoding="utf-8"
        )
    return tmp_path


def _model_config(
    model_path: str | Path,
    *,
    architecture: str = "Qwen3_5ForConditionalGeneration",
    max_model_len: int = 8193,
    logprobs_mode: str = "raw_logprobs",
    hf_config: Any = None,
) -> Any:
    return SimpleNamespace(
        model=str(model_path),
        architecture=architecture,
        max_model_len=max_model_len,
        logprobs_mode=logprobs_mode,
        runner_type="generate",
        is_hybrid=True,
        hf_config=hf_config or SimpleNamespace(),
        revision=None,
    )


def _strategy(
    tmp_path: Path,
    *,
    max_length: int = 8192,
    max_model_len: int = 8193,
    temperature: float | None = None,
) -> NimbleStrategy:
    codes, token_ids = _make_codes(35)
    _write_checkpoint(
        tmp_path,
        codes=codes,
        token_ids=token_ids,
        max_length=max_length,
        temperature=temperature,
    )
    tok = FakeTokenizer(codes)
    mc = _model_config(tmp_path, max_model_len=max_model_len)
    engine_client = SimpleNamespace(
        model_config=mc,
        vllm_config=SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=False)
        ),
    )
    renderer = SimpleNamespace(get_tokenizer=lambda: tok, _executor=None)
    ctx = ReadContext(
        engine_client=engine_client,
        online_renderer=SimpleNamespace(renderer=renderer),
    )
    return NimbleStrategy(ctx)


def test_select_read_strategy_and_rust_frontend_fallback(tmp_path: Path):
    _write_checkpoint(tmp_path)
    mc = _model_config(tmp_path)
    assert select_read_strategy(mc, ("generate",)) is NimbleStrategy
    assert _decisions_read_strategy(mc) == "NimbleStrategy"

    plain = _model_config(tmp_path / "missing")
    assert select_read_strategy(plain, ("generate",)) is NextTokenStrategy
    assert _decisions_read_strategy(plain) == "NextTokenStrategy"

    wrong_arch = _model_config(tmp_path, architecture="D3ForSequenceClassification")
    with pytest.raises(ValueError, match="NextTokenStrategy"):
        select_read_strategy(wrong_arch, ("generate",))


def test_codebook_mismatch_rejected(tmp_path: Path):
    codes, token_ids = _make_codes(10)
    bad_ids = [tid + 1 for tid in token_ids]
    _write_checkpoint(tmp_path, codes=codes, token_ids=bad_ids)
    tok = FakeTokenizer(codes)
    mc = _model_config(tmp_path)
    ctx = ReadContext(
        engine_client=SimpleNamespace(model_config=mc),
        online_renderer=SimpleNamespace(
            renderer=SimpleNamespace(get_tokenizer=lambda: tok, _executor=None)
        ),
    )
    with pytest.raises(ValueError, match="different token IDs"):
        NimbleStrategy(ctx)


def test_question_types_entropy_confidence():
    qtypes = nimble.nimble_question_types()

    q_choice = build_question(
        "team",
        "choice",
        "Which team?",
        {"billing": "payments", "shipping": "parcels"},
        255,
        labeled=False,
        question_types=qtypes,
    )
    ans_uniform = q_choice.type.answer(q_choice, [0.5, 0.5], 0.9)
    assert ans_uniform["confidence"] == pytest.approx(0.0, abs=1e-12)
    ans_certain = q_choice.type.answer(q_choice, [1.0, 0.0], 0.9)
    assert ans_certain["confidence"] == pytest.approx(1.0)

    q_single = build_question(
        "only",
        "choice",
        "Pick",
        {"only": None},
        255,
        labeled=False,
        question_types=qtypes,
    )
    assert q_single.type.answer(q_single, [1.0], 0.5)["confidence"] == 1.0

    q_noul = build_question(
        "urgent",
        "noul",
        "Urgent?",
        None,
        255,
        labeled=False,
        question_types=qtypes,
    )
    p = [0.8, 0.2]
    expected_conf = 1.0 - (-(0.8 * math.log(0.8) + 0.2 * math.log(0.2)) / math.log(2))
    ans_noul = q_noul.type.answer(q_noul, p, 0.99)
    assert ans_noul["noul"] == 0.8
    assert ans_noul["probabilities"] == {"yes": 0.8, "no": 0.2}
    assert ans_noul["confidence"] == pytest.approx(expected_conf)

    q_score = build_question(
        "sev",
        "score",
        "Rate",
        [{"level": 0, "ok": True}, {"level": 1, "ok": False}],
        255,
        labeled=False,
        question_types=qtypes,
    )
    ans_score = q_score.type.answer(q_score, [0.25, 0.75], 0.95)
    assert ans_score["legend"] == {
        "0": '{"level": 0, "ok": true}',
        "1": '{"level": 1, "ok": false}',
    }
    assert ans_score["score"] == pytest.approx(0.75)


def test_blank_state_and_structured_criteria_schema():
    qtypes = nimble.nimble_question_types()
    assert nimble.render_state("") == '""'
    assert nimble.render_state("   ") == '"   "'
    assert nimble.render_state({"a": 1}) == '{"a": 1}'

    q_choice = build_question(
        "action",
        "choice",
        {"task": "route"},
        {"refund": {"allowed": True}, "deny": None},
        255,
        labeled=False,
        question_types=qtypes,
    )
    q_noul = build_question(
        "flag",
        "noul",
        "Damaged?",
        None,
        255,
        labeled=False,
        question_types=qtypes,
    )
    fields = nimble.build_schema_fields([q_choice, q_noul])
    assert fields[0]["description"] == '{"task": "route"}'
    assert fields[0]["choices"] == [
        {"value": "refund", "description": '{"allowed": true}'},
        {"value": "deny", "description": "deny"},
    ]
    assert fields[1]["choices"] == [
        {"value": False, "description": "No"},
        {"value": True, "description": "Yes"},
    ]


@pytest.mark.asyncio
async def test_read_noul_order_wide_choices_and_temperature(tmp_path: Path):
    strategy = _strategy(tmp_path, temperature=2.0)
    q_noul = build_question(
        "eligible",
        "noul",
        "Eligible?",
        None,
        strategy.limits().max_options,
        labeled=False,
        question_types=strategy.question_types,
    )
    q_wide = build_question(
        "queue",
        "choice",
        "Pick queue",
        {f"q{i:02d}": f"desc {i}" for i in range(30)},
        strategy.limits().max_options,
        labeled=False,
        question_types=strategy.question_types,
    )

    def _fake_read(cand_ids: list[int], logprobs: list[float]) -> Any:
        out = SimpleNamespace(
            outputs=[SimpleNamespace(token_ids=[cand_ids[0]])],
            prompt_token_ids=[1, 2, 3],
            num_cached_tokens=0,
            num_cache_creation_tokens=0,
        )
        return SimpleNamespace(result=out, logprobs=logprobs)

    # Noul: A=false (-2.0), B=true (0.0); T=2.0 -> softmax([-1, 0]), [yes, no].
    noul_lps = [-2.0, 0.0]
    wide_lps = [-5.0] * 30
    wide_lps[27] = -0.1

    fake_reads = [
        _fake_read(strategy.token_ids[:2], noul_lps),
        _fake_read(strategy.token_ids[:30], wide_lps),
    ]
    with patch(
        "vllm.entrypoints.openai.decisions.strategies.next_token_label_reads",
        new=AsyncMock(return_value=fake_reads),
    ) as mock_reads:
        reads = await strategy.read(
            [q_noul, q_wide],
            None,
            strategy.render_state(""),
            request_id="req-1",
            chat_template_kwargs={"enable_thinking": False},
            lora_request=None,
            priority=0,
        )
    assert mock_reads.await_count == 1
    # Single pass for all 30 candidates (MAX_LOGPROB_TOKEN_IDS=256).
    _, _, params, *_ = mock_reads.call_args.args
    assert len(params) == 2
    assert params[0].logprob_token_ids == strategy.token_ids[:2]
    assert params[1].logprob_token_ids == strategy.token_ids[:30]
    assert params[0].detokenize is False

    # Verify T=2.0 scaling and noul [yes, no] reversal
    exp_yes = 1.0 / (1.0 + math.exp(-1.0))
    assert reads[0].probs[0] == pytest.approx(exp_yes)
    assert reads[0].probs[1] == pytest.approx(1.0 - exp_yes)
    assert reads[1].probs[27] == max(reads[1].probs)

    with pytest.raises(StructuredDecisionError, match="fixed prompt"):
        await strategy.read(
            [q_noul],
            "extra system instructions",
            "ctx",
            request_id="req-2",
            chat_template_kwargs=None,
            lora_request=None,
            priority=0,
        )

    with pytest.raises(StructuredDecisionError, match="fixed prompt"):
        await strategy.read(
            [q_noul],
            None,
            "ctx",
            request_id="req-3",
            chat_template_kwargs={"enable_thinking": True},
            lora_request=None,
            priority=0,
        )


@pytest.mark.asyncio
async def test_prompt_over_max_length_rejected_without_truncation(tmp_path: Path):
    strategy = _strategy(tmp_path, max_length=50, max_model_len=8193)
    questions = [
        build_question(
            f"q{i}",
            "noul",
            "Eligible?",
            None,
            strategy.limits().max_options,
            labeled=False,
            question_types=strategy.question_types,
        )
        for i in range(3)
    ]
    encode_calls = 0
    orig_encode = strategy.tokenizer.encode

    def counting_encode(text: str, *, add_special_tokens: bool = True) -> list[int]:
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode(text, add_special_tokens=add_special_tokens)

    strategy.tokenizer.encode = counting_encode
    with pytest.raises(StructuredDecisionError, match="Nothing was truncated"):
        await strategy.read(
            questions,
            None,
            "x" * 200,
            request_id="req-long",
            chat_template_kwargs=None,
            lora_request=None,
            priority=0,
        )
    # Rejects at the first oversized prompt without encoding the remaining questions.
    assert encode_calls == 1
